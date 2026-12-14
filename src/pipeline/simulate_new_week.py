"""Simulate one week of new data arriving, end to end.

Before: the feature store holds readings up to 10 June 2020. Settings are tuned on a
validation period (tune.py) and the first champion is trained.

Then the week of 11-17 June arrives. The feature store is rebuilt with it, the drift
report compares the newest weather with the champion's training weather, and the
drift-gated pipeline decides whether to retrain. A candidate replaces the champion
only if it has lower MAE on the newest data, which neither model was trained on.

Run from the repository root:
    PYTHONPATH=. python src/pipeline/simulate_new_week.py

Writes the champion model, best_params.json, tuning_report.json, the feature store,
the monitoring data (reference_data.csv, current_data.csv), the drift report and
data/processed/new_week_simulation.json.
"""
import json
import shutil
from pathlib import Path

import pandas as pd
import xgboost as xgb

from src.feature_store.materialize import build_feature_dataset
from src.features.build_features import FEATURES
from src.monitoring.generate_report import generate_drift_report
from src.pipeline.run_pipeline import run_pipeline
from src.pipeline.train import train_candidate
from src.pipeline.tune import tune

_ROOT      = Path(__file__).resolve().parents[2]
_CHAMPION  = _ROOT / "models" / "xgb_champion.json"
_CANDIDATE = _ROOT / "models" / "xgb_candidate.json"
_PROCESSED = _ROOT / "data" / "processed"
_SUMMARY   = _PROCESSED / "new_week_simulation.json"

NEW_WEEK_START = pd.Timestamp("2020-06-11 00:00")
TEST_SIZE      = 0.2   # same split as train.py and evaluate.py


def split_position(store: pd.DataFrame) -> int:
    """First row of the test set (the last 20% in time order)."""
    return int(len(store) * (1 - TEST_SIZE))


def period(store: pd.DataFrame, start: int, end: int) -> list:
    return [str(store["DATE_TIME"].iloc[start]), str(store["DATE_TIME"].iloc[end - 1])]


def write_monitoring_data(store: pd.DataFrame, train_end: pd.Timestamp) -> dict:
    """reference = the champion's training rows; current = the test set (newest data).
    Both get the deployed champion's predictions, for the dashboard and the drift check."""
    booster = xgb.Booster()
    booster.load_model(str(_CHAMPION))
    out = store[FEATURES].copy()
    out["ACTUAL_AC_POWER"] = store["AC_POWER"].values
    out["PREDICTED_AC_POWER"] = booster.predict(xgb.DMatrix(store[FEATURES]))
    out["ERROR"] = out["ACTUAL_AC_POWER"] - out["PREDICTED_AC_POWER"]

    reference = out[(store["DATE_TIME"] <= train_end).values]
    current = out.iloc[split_position(store):]
    reference.to_csv(_PROCESSED / "reference_data.csv", index=False)
    current.to_csv(_PROCESSED / "current_data.csv", index=False)

    day = current["ACTUAL_AC_POWER"] > 0
    return {"reference_rows": len(reference), "current_rows": len(current),
            "champion_mae_on_current_kW": round(float(current.loc[day, "ERROR"].abs().mean()), 2)}


def main() -> None:
    # ── 1. Before the new week ────────────────────────────
    print("\n" + "=" * 55 + "\n  1. BEFORE THE NEW WEEK (data up to 10 June)\n" + "=" * 55)
    store = build_feature_dataset(until=str(NEW_WEEK_START - pd.Timedelta(minutes=15)))
    tuning = tune()
    train_candidate()
    shutil.copy(_CANDIDATE, _CHAMPION)             # first deployment: no champion to beat yet
    first_split = split_position(store)
    first_train_end = store["DATE_TIME"].iloc[first_split - 1]
    print(f"🚀 First champion deployed (trained on {period(store, 0, first_split)})")

    # ── 2. The new week arrives ───────────────────────────
    print("\n" + "=" * 55 + "\n  2. NEW WEEK ARRIVES (11-17 June)\n" + "=" * 55)
    store = build_feature_dataset()
    split = split_position(store)
    monitoring = write_monitoring_data(store, first_train_end)
    print(f"   Deployed champion on the newest data: MAE {monitoring['champion_mae_on_current_kW']:,.1f} kW")
    drift = generate_drift_report()
    result = run_pipeline()

    # ── 3. After the cycle: monitoring files for the deployed champion ──
    final_train_end = store["DATE_TIME"].iloc[split - 1] if result["promoted"] else first_train_end
    write_monitoring_data(store, final_train_end)
    generate_drift_report()

    summary = {
        "before_new_week": {
            "data_until": str(NEW_WEEK_START - pd.Timedelta(minutes=15)),
            "tuning_fit_period": tuning["fit_period"],
            "tuning_validation_period": tuning["validation_period"],
            "best_params": tuning["best_params"],
            "best_validation_mae_kW": tuning["best_validation_mae_kW"],
            "previous_settings_validation_mae_kW": tuning["previous_settings_validation_mae_kW"],
            "first_champion_trained_on": [str(store["DATE_TIME"].iloc[0]), str(first_train_end)],
        },
        "new_week": {
            "added": [str(NEW_WEEK_START), str(store["DATE_TIME"].iloc[-1])],
            "test_set": period(store, split, len(store)),
            "candidate_trained_on": period(store, 0, split),
        },
        "drift_at_arrival": {
            "features": {k: v["p_value"] for k, v in drift["features"].items()},
            "drifted_features": drift["summary"]["drifted_features"],
            "total_features": drift["summary"]["total_features"],
        },
        "pipeline": {
            "retrained": result["retrained"],
            "champion_mae_kW": result.get("evaluation", {}).get("champion_mae"),
            "candidate_mae_kW": result.get("evaluation", {}).get("candidate_mae"),
            "promoted": result["promoted"],
        },
    }
    _SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n✅ Summary saved → {_SUMMARY}")


if __name__ == "__main__":
    main()
