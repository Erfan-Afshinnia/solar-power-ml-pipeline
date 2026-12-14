"""Tune XGBoost settings on a validation period that comes before the test set.

The pipeline tests models on the last 20% of the feature store (in time order).
Tuning never looks at that part. It splits the first 80% again in time order:
the first 80% of it to fit each setting, and the last 20% to validate it.
The settings in use before tuning are scored too, and the best on validation wins.

Run from the repository root:
    PYTHONPATH=. python src/pipeline/tune.py

Writes models/best_params.json and models/tuning_report.json.
"""
import json
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import ParameterSampler

from src.features.build_features import FEATURES

_ROOT   = Path(__file__).resolve().parents[2]
_STORE  = _ROOT / "feature_repo" / "data" / "features.parquet"
_PARAMS = _ROOT / "models" / "best_params.json"
_REPORT = _ROOT / "models" / "tuning_report.json"

TEST_SIZE       = 0.2   # same test set as train.py and evaluate.py
VALIDATION_SIZE = 0.2   # share of the remaining data used to validate
N_TRIALS        = 40
SEARCH_SPACE = {
    "n_estimators":     [100, 200, 300, 500, 800],
    "learning_rate":    [0.03, 0.05, 0.1, 0.2],
    "max_depth":        [3, 4, 5, 6, 8],
    "min_child_weight": [1, 3, 5, 10],
    "subsample":        [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
}


def tuning_split(n_rows: int) -> tuple[int, int]:
    """Row positions (fit_end, validation_end). The test set starts at validation_end."""
    validation_end = int(n_rows * (1 - TEST_SIZE))
    fit_end = int(validation_end * (1 - VALIDATION_SIZE))
    return fit_end, validation_end


def validation_mae(params: dict, x_fit, y_fit, x_val, y_val) -> float:
    """Daytime MAE on the validation period, as in the rest of the pipeline."""
    model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1).fit(x_fit, y_fit)
    pred = model.predict(x_val)
    day = (y_val > 0).values
    return float(mean_absolute_error(y_val[day], pred[day]))


def tune(n_trials: int = N_TRIALS, seed: int = 42) -> dict:
    df = pd.read_parquet(_STORE)
    fit_end, val_end = tuning_split(len(df))
    x, y = df[FEATURES], df["AC_POWER"]
    x_fit, y_fit = x.iloc[:fit_end], y.iloc[:fit_end]
    x_val, y_val = x.iloc[fit_end:val_end], y.iloc[fit_end:val_end]

    def period(start: int, end: int) -> list:
        return [str(df["DATE_TIME"].iloc[start]), str(df["DATE_TIME"].iloc[end - 1])]

    print("── Tuning XGBoost ───────────────────────────────")
    print(f"   Fit:        {period(0, fit_end)} ({fit_end} rows)")
    print(f"   Validation: {period(fit_end, val_end)} ({val_end - fit_end} rows)")
    print(f"   Test set (not used): from {df['DATE_TIME'].iloc[val_end]}")

    trials = []
    for params in ParameterSampler(SEARCH_SPACE, n_iter=n_trials, random_state=seed):
        params = dict(sorted(params.items()))
        trials.append({"params": params,
                       "validation_mae_kW": round(validation_mae(params, x_fit, y_fit, x_val, y_val), 2)})

    previous = json.loads(_PARAMS.read_text()) if _PARAMS.exists() else None
    if previous is not None:
        previous = dict(sorted(previous.items()))
        trials.append({"params": previous, "previous_settings": True,
                       "validation_mae_kW": round(validation_mae(previous, x_fit, y_fit, x_val, y_val), 2)})

    best = min(trials, key=lambda t: t["validation_mae_kW"])
    print(f"   Best validation MAE: {best['validation_mae_kW']:,.1f} kW with {best['params']}")
    if previous is not None:
        print(f"   Previous settings:   {trials[-1]['validation_mae_kW']:,.1f} kW")

    _PARAMS.write_text(json.dumps(best["params"], indent=2) + "\n")
    report = {
        "fit_period": period(0, fit_end),
        "validation_period": period(fit_end, val_end),
        "test_set_starts": str(df["DATE_TIME"].iloc[val_end]),
        "metric": "daytime MAE (kW) on the validation period",
        "n_random_trials": n_trials,
        "search_space": SEARCH_SPACE,
        "best_params": best["params"],
        "best_validation_mae_kW": best["validation_mae_kW"],
        "previous_settings_validation_mae_kW": trials[-1]["validation_mae_kW"] if previous is not None else None,
        "trials": sorted(trials, key=lambda t: t["validation_mae_kW"]),
    }
    _REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"✅ Saved → {_PARAMS.name}, {_REPORT.name}")
    return report


if __name__ == "__main__":
    tune()
