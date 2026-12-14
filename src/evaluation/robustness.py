"""Week-by-week test, second-plant check and 1-hour-ahead forecast.

Run from the repository root:
    PYTHONPATH=. python src/evaluation/robustness.py

Writes to data/processed/:
    weekly_estimation_results.csv
    forecast_1h_results.csv
    robustness_and_forecast.png

All errors are on daytime rows only (actual power > 0), as in the rest of the repo.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import FEATURES, build_features
from src.validation.schemas import generation_schema, validate, weather_schema

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
PARAMS = json.loads((ROOT / "models" / "best_params.json").read_text())

# Four 7-day test weeks. For each, the model is trained on all data before it.
WEEKS = pd.to_datetime(["2020-05-21", "2020-05-28", "2020-06-04", "2020-06-11"])
WEEK = pd.Timedelta(days=7)
PHYS = ["IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"]
DATE_FORMATS = {1: "%d-%m-%Y %H:%M", 2: "%Y-%m-%d %H:%M:%S"}
H = 4      # forecast horizon: 4 x 15 min = 1 hour
DAY = 96   # 15-minute steps per day
SEEDS = (0, 1, 2, 3, 42)


# ── Data ──────────────────────────────────────────────────

def load_plant(n: int):
    gen = pd.read_csv(RAW / f"Plant_{n}_Generation_Data.csv")
    weather = pd.read_csv(RAW / f"Plant_{n}_Weather_Sensor_Data.csv")
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format=DATE_FORMATS[n])
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"])
    validate(gen, generation_schema)
    validate(weather, weather_schema)
    return gen, weather


def feature_table(gen: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Same steps as src/feature_store/materialize.py, plus a count of inverters reporting."""
    agg = (gen.groupby("DATE_TIME")
              .agg(AC_POWER=("AC_POWER", "sum"), N_INV=("SOURCE_KEY", "nunique"))
              .reset_index())
    df = pd.merge(
        agg,
        weather[["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]],
        on="DATE_TIME", how="inner",
    ).sort_values("DATE_TIME").reset_index(drop=True)
    return pd.concat([df[["DATE_TIME", "AC_POWER", "N_INV"]], build_features(df)], axis=1)


def fault_free_mask(gen: pd.DataFrame, weather: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """True where every inverter reported and none showed zero output in daylight."""
    irr = weather.set_index("DATE_TIME")["IRRADIATION"].reindex(gen["DATE_TIME"]).values
    faulty = gen.loc[(irr > 0.2) & (gen["AC_POWER"] == 0), "DATE_TIME"].unique()
    n_inv = gen["SOURCE_KEY"].nunique()
    return ((df["N_INV"] == n_inv) & ~df["DATE_TIME"].isin(faulty)).values


def data_quality(n: int, gen: pd.DataFrame, weather: pd.DataFrame, df: pd.DataFrame) -> None:
    irr = weather.set_index("DATE_TIME")["IRRADIATION"].reindex(gen["DATE_TIME"]).values
    daylight = gen[irr > 0.2]
    zero_share = (daylight["AC_POWER"] == 0).groupby(daylight["SOURCE_KEY"]).mean()
    n_inv = gen["SOURCE_KEY"].nunique()
    print(f"Plant {n}: {len(gen):,} generation rows, {n_inv} inverters, "
          f"{(df['N_INV'] < n_inv).sum()} time steps missing some inverters")
    print(f"   daylight readings with zero output: {100 * (daylight['AC_POWER'] == 0).mean():.1f}% | "
          f"inverters with zero output in >10% of daylight readings: {(zero_share > 0.1).sum()} | "
          f"corr(irradiation, AC power): {df[['IRRADIATION', 'AC_POWER']].corr().iloc[0, 1]:.3f}")


def fit_xgb(X, y, seed: int = 42):
    return xgb.XGBRegressor(**PARAMS, random_state=seed, n_jobs=-1).fit(X, y)


def week_masks(times: pd.Series, start: pd.Timestamp):
    train = (times < start).values
    test = ((times >= start) & (times < start + WEEK)).values
    return train, test


# ── 1. Week-by-week test of the estimation model ─────────

def weekly_test(plants: dict, fault_free: dict) -> pd.DataFrame:
    rows = []
    for n, df in plants.items():
        for k, start in enumerate(WEEKS, 1):
            train, test = week_masks(df["DATE_TIME"], start)
            X_tr, y_tr = df.loc[train, FEATURES], df.loc[train, "AC_POWER"].values
            X_te, y_te = df.loc[test, FEATURES], df.loc[test, "AC_POWER"].values

            pred = fit_xgb(X_tr, y_tr).predict(X_te)
            linear = make_pipeline(StandardScaler(), LinearRegression()).fit(X_tr[PHYS], y_tr)
            pred_lin = linear.predict(X_te[PHYS])

            day = y_te > 0
            ok = day & fault_free[n][test]
            mae = mean_absolute_error(y_te[day], pred[day])
            rows.append({
                "plant": n, "test_week": k, "test_week_start": start.date(),
                "train_days": round(train.sum() / DAY, 1), "daytime_rows": int(day.sum()),
                "xgboost_mae_kW": mae, "xgboost_r2": r2_score(y_te[day], pred[day]),
                "xgboost_mae_pct_of_mean_daytime_output": 100 * mae / y_te[day].mean(),
                "linear_mae_kW": mean_absolute_error(y_te[day], pred_lin[day]),
                "xgboost_mae_fault_free_rows_kW": mean_absolute_error(y_te[ok], pred[ok]) if ok.any() else np.nan,
                "fault_free_daytime_rows": int(ok.sum()),
            })
    return pd.DataFrame(rows)


def repo_split_check(df: pd.DataFrame) -> None:
    """Plant 2 on the same 80/20 time split as src/pipeline/train.py."""
    s = int(len(df) * 0.8)
    pred = fit_xgb(df[FEATURES].iloc[:s], df["AC_POWER"].iloc[:s]).predict(df[FEATURES].iloc[s:])
    y = df["AC_POWER"].iloc[s:].values
    day = y > 0
    print(f"Plant 2, 80/20 split: daytime MAE {mean_absolute_error(y[day], pred[day]):,.1f} kW, "
          f"R2 {r2_score(y[day], pred[day]):.4f}")


# ── 2. 1-hour-ahead forecast ──────────────────────────────

def forecast_table(df: pd.DataFrame) -> pd.DataFrame:
    """Inputs known at time t only; target is plant AC power at t + 1 hour."""
    s = df.set_index("DATE_TIME")[["AC_POWER", "IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"]]
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="15min"))  # gaps stay empty
    ac, irr = s["AC_POWER"], s["IRRADIATION"]
    f = pd.DataFrame(index=s.index)
    for lag in (0, 1, 2, 4):
        f[f"ac_lag{lag}"] = ac.shift(lag)
    for lag in (0, 1, 4):
        f[f"irr_lag{lag}"] = irr.shift(lag)
    f["mod_t"] = s["MODULE_TEMPERATURE"]
    f["amb_t"] = s["AMBIENT_TEMPERATURE"]
    f["ac_yday_target"] = ac.shift(DAY - H)    # power at the target's time of day, yesterday
    f["irr_yday_target"] = irr.shift(DAY - H)
    target_time = f.index + pd.Timedelta(minutes=15 * H)
    tod = (target_time.hour * 60 + target_time.minute) / 1440
    f["tod_sin"] = np.sin(2 * np.pi * tod)
    f["tod_cos"] = np.cos(2 * np.pi * tod)
    f["target"] = ac.shift(-H)
    f["target_time"] = target_time
    return f.dropna()


FC_FEATURES = ["ac_lag0", "ac_lag1", "ac_lag2", "ac_lag4", "irr_lag0", "irr_lag1", "irr_lag4",
               "mod_t", "amb_t", "ac_yday_target", "irr_yday_target", "tod_sin", "tod_cos"]


def scaled_persistence(df: pd.DataFrame, f: pd.DataFrame, test: np.ndarray, cutoff: pd.Timestamp) -> np.ndarray:
    """Power now times the usual change over the next hour at that time of day.
    The usual daily shape comes from data before the test week only."""
    past = df[df["DATE_TIME"] < cutoff]
    profile = past.groupby(past["DATE_TIME"].dt.hour * 60 + past["DATE_TIME"].dt.minute)["AC_POWER"].mean()
    now = f.index[test]
    tgt = pd.DatetimeIndex(f["target_time"].values[test])
    p_now = profile.reindex(now.hour * 60 + now.minute).values
    p_tgt = profile.reindex(tgt.hour * 60 + tgt.minute).values
    ok = p_now > 0.05 * profile.max()
    out = np.where(ok, f["ac_lag0"].values[test] * p_tgt / np.where(ok, p_now, 1), p_tgt)
    return np.nan_to_num(out)


def forecast_test(plants: dict):
    rows, example = [], {}
    for n, df in plants.items():
        f = forecast_table(df)
        for k, start in enumerate(WEEKS, 1):
            train, test = week_masks(f["target_time"], start)
            y = f["target"].values[test]
            day = y > 0
            preds = {seed: np.clip(fit_xgb(f.loc[train, FC_FEATURES], f["target"].values[train], seed)
                                   .predict(f.loc[test, FC_FEATURES]), 0, None) for seed in SEEDS}
            pred = preds[42]
            base = {
                "persistence": f["ac_lag0"].values[test],
                "scaled_persistence": scaled_persistence(df, f, test, start),
                "yesterday": f["ac_yday_target"].values[test],
            }
            mae = mean_absolute_error(y[day], pred[day])
            mae_base = {name: mean_absolute_error(y[day], b[day]) for name, b in base.items()}
            seed_skill = [100 * (1 - mean_absolute_error(y[day], p[day]) / mae_base["scaled_persistence"])
                          for p in preds.values()]
            rows.append({
                "plant": n, "test_week": k, "test_week_start": start.date(), "daytime_rows": int(day.sum()),
                "forecast_mae_kW": mae, "forecast_r2": r2_score(y[day], pred[day]),
                "forecast_mae_pct_of_mean_daytime_output": 100 * mae / y[day].mean(),
                "persistence_mae_kW": mae_base["persistence"],
                "scaled_persistence_mae_kW": mae_base["scaled_persistence"],
                "yesterday_mae_kW": mae_base["yesterday"],
                "skill_vs_persistence_pct": 100 * (1 - mae / mae_base["persistence"]),
                "skill_vs_scaled_persistence_pct": 100 * (1 - mae / mae_base["scaled_persistence"]),
                "skill_vs_scaled_persistence_mean_of_5_seeds_pct": np.mean(seed_skill),
            })
            if n == 1 and k == len(WEEKS):
                example = pd.DataFrame({"target_time": f["target_time"].values[test], "actual": y,
                                        "forecast": pred, "scaled": base["scaled_persistence"]})
    return pd.DataFrame(rows), example


# ── 3. Figure ─────────────────────────────────────────────

def make_figure(weekly: pd.DataFrame, forecast: pd.DataFrame, example: pd.DataFrame, path: Path) -> None:
    # matplotlib is a dev dependency, so it is imported here and not at the top of the module
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # Example day: the test day with the median forecast error of the last week (a typical day).
    example["date"] = pd.to_datetime(example["target_time"]).dt.date
    full_days = example.groupby("date").size()
    daily_err = (example[example["actual"] > 0]
                 .assign(err=lambda d: (d["actual"] - d["forecast"]).abs())
                 .groupby("date")["err"].mean())
    daily_err = daily_err[full_days.reindex(daily_err.index) >= 90].sort_values()
    day_pick = daily_err.index[len(daily_err) // 2]
    ex = example[example["date"] == day_pick]
    t = pd.to_datetime(ex["target_time"])
    keep = (t >= pd.Timestamp(f"{day_pick} 05:00")) & (t <= pd.Timestamp(f"{day_pick} 19:30"))
    ex, t = ex[keep], t[keep]

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlelocation": "left"})
    orange, dark, grey = "#D55E00", "#333333", "#9A9A9A"
    x = np.arange(1, len(WEEKS) + 1)
    labels = [d.strftime("%d %b") for d in WEEKS]

    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.55, wspace=0.32)
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    for n, col, mk in ((1, orange, "o"), (2, "#6B6B6B", "s")):
        d = weekly[weekly["plant"] == n]
        a.plot(x, d["xgboost_mae_pct_of_mean_daytime_output"], color=col, marker=mk, ms=4, lw=1.2)
        a.text(4.15, d["xgboost_mae_pct_of_mean_daytime_output"].iloc[-1], f"Plant {n}",
               color=col, va="center")
    a.set_xticks(x, labels)
    a.set_xlim(0.7, 4.9)
    a.set_ylim(0, 33)
    a.set_ylabel("MAE (% of mean\ndaytime output)")
    a.set_xlabel("Test week starting")
    a.set_title("Estimation model, week by week")

    d1 = forecast[forecast["plant"] == 1]
    for col_name, label, col, mk, ls, lw in (
        ("forecast_mae_kW", "Forecast (XGBoost)", orange, "o", "-", 1.6),
        ("scaled_persistence_mae_kW", "Scaled persistence", dark, "D", "--", 1.0),
        ("yesterday_mae_kW", "Same time yesterday", grey, "^", ":", 1.0),
        ("persistence_mae_kW", "Persistence", grey, "s", "-", 1.0),
    ):
        b.plot(x, d1[col_name] / 1000, color=col, marker=mk, ms=4, ls=ls, lw=lw, label=label)
    b.set_xticks(x, labels)
    b.set_xlim(0.7, 4.3)
    b.set_ylim(0, 7.2)
    b.set_ylabel("Daytime MAE (MW)")
    b.set_xlabel("Test week starting")
    b.set_title("1-hour forecast vs simple guesses, Plant 1")
    b.legend(loc="upper left", ncol=2, handlelength=1.8, columnspacing=0.9, borderaxespad=0.1)

    c.plot(t, ex["actual"] / 1000, color=dark, lw=1.2, label="Actual")
    c.plot(t, ex["forecast"] / 1000, color=orange, lw=1.3, ls="--", label="Forecast (XGBoost)")
    c.plot(t, ex["scaled"] / 1000, color=grey, lw=1.0, ls=":", label="Scaled persistence")
    c.xaxis.set_major_locator(mdates.HourLocator(byhour=range(6, 20, 2)))
    c.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    c.margins(x=0.01)
    c.set_ylim(0, 34)
    c.set_ylabel("AC power (MW)")
    c.set_xlabel(f"Time on {pd.Timestamp(day_pick).strftime('%d %b %Y')} (a typical test day)")
    c.set_title("Example test day, Plant 1: predictions made 1 hour ahead")
    c.legend(loc="upper right", borderaxespad=0.1)

    for ax, letter, dx in ((a, "a", -0.22), (b, "b", -0.2), (c, "c", -0.085)):
        ax.text(dx, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────

def main() -> None:
    plants, fault_free = {}, {}
    print("── Data quality ──────────────────────────────────")
    for n in (1, 2):
        gen, weather = load_plant(n)
        plants[n] = feature_table(gen, weather)
        fault_free[n] = fault_free_mask(gen, weather, plants[n])
        data_quality(n, gen, weather, plants[n])

    print("\n── 1. Week-by-week test (estimation model) ───────")
    weekly = weekly_test(plants, fault_free)
    for n in (1, 2):
        d = weekly[weekly["plant"] == n]
        print(f"Plant {n}: daytime MAE {d['xgboost_mae_kW'].min():,.0f}-{d['xgboost_mae_kW'].max():,.0f} kW "
              f"({d['xgboost_mae_pct_of_mean_daytime_output'].min():.1f}-"
              f"{d['xgboost_mae_pct_of_mean_daytime_output'].max():.1f}% of mean daytime output), "
              f"R2 {d['xgboost_r2'].min():.3f}-{d['xgboost_r2'].max():.3f}")
    repo_split_check(plants[2])

    print("\n── 2. 1-hour-ahead forecast ──────────────────────")
    forecast, example = forecast_test(plants)
    for n in (1, 2):
        d = forecast[forecast["plant"] == n]
        print(f"Plant {n}: forecast MAE {d['forecast_mae_kW'].min():,.0f}-{d['forecast_mae_kW'].max():,.0f} kW | "
              f"better than persistence by {d['skill_vs_persistence_pct'].min():.0f}-"
              f"{d['skill_vs_persistence_pct'].max():.0f}% | "
              f"better than scaled persistence by {d['skill_vs_scaled_persistence_mean_of_5_seeds_pct'].mean():.0f}% "
              f"on average (5 seeds)")

    OUT.mkdir(parents=True, exist_ok=True)
    weekly.round(4).to_csv(OUT / "weekly_estimation_results.csv", index=False)
    forecast.round(4).to_csv(OUT / "forecast_1h_results.csv", index=False)
    make_figure(weekly, forecast, example, OUT / "robustness_and_forecast.png")
    print(f"\nSaved results and figure to {OUT}")


if __name__ == "__main__":
    main()
