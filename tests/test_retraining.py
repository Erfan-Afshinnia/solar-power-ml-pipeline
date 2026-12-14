import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parents[1]))

from src.monitoring import generate_report
from src.monitoring.generate_report import detect_drift
from src.pipeline import promote
from src.pipeline import run_pipeline as rp
from src.pipeline.tune import tuning_split


# ── Drift detection (KS test) ─────────────────────────────

def test_no_drift_for_same_distribution():
    rng = np.random.default_rng(0)
    result = detect_drift(pd.Series(rng.normal(0, 1, 500)), pd.Series(rng.normal(0, 1, 500)))
    assert result["drift_detected"] is False


def test_drift_for_shifted_distribution():
    rng = np.random.default_rng(0)
    result = detect_drift(pd.Series(rng.normal(0, 1, 500)), pd.Series(rng.normal(2, 1, 500)))
    assert result["drift_detected"] is True


def test_drift_check_uses_weather_features_only():
    """Calendar features always differ between periods, so they must not count as drift."""
    assert generate_report.FEATURE_COLS == ["IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"]


def test_calendar_shift_alone_is_not_drift(tmp_path, monkeypatch):
    """Same weather, different dates: the report must show no drift."""
    rng = np.random.default_rng(1)

    def period(start):
        n = 96 * 7
        dates = pd.date_range(start, periods=n, freq="15min")
        return pd.DataFrame({
            "IRRADIATION": rng.uniform(0, 1, n), "MODULE_TEMPERATURE": rng.normal(35, 5, n),
            "AMBIENT_TEMPERATURE": rng.normal(28, 3, n),
            "MONTH": dates.month, "DAY_OF_YEAR": dates.dayofyear,
        })

    period("2020-05-15").to_csv(tmp_path / "ref.csv", index=False)
    period("2020-06-11").to_csv(tmp_path / "cur.csv", index=False)
    monkeypatch.setattr(generate_report, "_REF", tmp_path / "ref.csv")
    monkeypatch.setattr(generate_report, "_CUR", tmp_path / "cur.csv")
    monkeypatch.setattr(generate_report, "_OUT", tmp_path / "drift_report.json")
    report = generate_report.generate_drift_report()
    assert report["summary"]["drifted_features"] == 0
    assert "MONTH" not in report["features"] and "DAY_OF_YEAR" not in report["features"]


# ── Tuning ────────────────────────────────────────────────

@pytest.mark.parametrize("n_rows", [2487, 3157, 1000])
def test_tuning_never_uses_the_test_set(n_rows):
    """Fit and validation rows must all come before the test set (the last 20%)."""
    fit_end, validation_end = tuning_split(n_rows)
    test_start = int(n_rows * 0.8)
    assert 0 < fit_end < validation_end <= test_start


# ── Drift gate ────────────────────────────────────────────

def use_drift_report(tmp_path, monkeypatch, drift_pct):
    report = tmp_path / "drift_report.json"
    report.write_text(json.dumps({"summary": {
        "total_features": 8,
        "drifted_features": round(drift_pct * 8 / 100),
        "drift_pct": drift_pct,
    }}))
    monkeypatch.setattr(rp, "_DRIFT", report)


@pytest.mark.parametrize("drift_pct, retrain", [(62.5, True), (50.0, True), (12.5, False)])
def test_drift_threshold(tmp_path, monkeypatch, drift_pct, retrain):
    use_drift_report(tmp_path, monkeypatch, drift_pct)
    assert rp.check_drift_threshold(threshold=0.5) is retrain


def test_missing_drift_report_triggers_retraining(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "_DRIFT", tmp_path / "missing.json")
    assert rp.check_drift_threshold() is True


def fake_pipeline_steps(monkeypatch):
    """Replace training, evaluation and promotion with stubs that record calls."""
    calls = []
    monkeypatch.setattr(rp, "train_candidate", lambda: calls.append("train") or {"mae": 1.0, "r2": 1.0})
    monkeypatch.setattr(rp, "evaluate_models", lambda: {
        "candidate_wins": False, "champion_mae": 1.0, "candidate_mae": 2.0, "improvement": -1.0})
    monkeypatch.setattr(rp, "promote_candidate", lambda evaluation: False)
    return calls


def test_low_drift_skips_training(tmp_path, monkeypatch):
    use_drift_report(tmp_path, monkeypatch, 12.5)
    calls = fake_pipeline_steps(monkeypatch)
    rp.run_pipeline()
    assert calls == []


def test_high_drift_trains(tmp_path, monkeypatch):
    use_drift_report(tmp_path, monkeypatch, 62.5)
    calls = fake_pipeline_steps(monkeypatch)
    rp.run_pipeline()
    assert calls == ["train"]


def test_force_trains_even_with_low_drift(tmp_path, monkeypatch):
    use_drift_report(tmp_path, monkeypatch, 12.5)
    calls = fake_pipeline_steps(monkeypatch)
    rp.run_pipeline(force=True)
    assert calls == ["train"]


# ── Champion promotion ────────────────────────────────────

def use_model_files(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    champion, candidate = models / "xgb_champion.json", models / "xgb_candidate.json"
    history = models / "promotion_history.json"
    champion.write_text("champion")
    candidate.write_text("candidate")
    monkeypatch.setattr(promote, "_ROOT", tmp_path)
    monkeypatch.setattr(promote, "_CHAMPION", champion)
    monkeypatch.setattr(promote, "_CANDIDATE", candidate)
    monkeypatch.setattr(promote, "_HISTORY", history)
    return models, champion, history


def test_worse_candidate_is_not_promoted(tmp_path, monkeypatch):
    models, champion, history = use_model_files(tmp_path, monkeypatch)
    promoted = promote.promote_candidate({
        "candidate_wins": False, "champion_mae": 400.0, "candidate_mae": 450.0, "improvement": -50.0})
    assert promoted is False
    assert champion.read_text() == "champion"
    assert not history.exists()


def test_better_candidate_is_promoted_with_backup(tmp_path, monkeypatch):
    models, champion, history = use_model_files(tmp_path, monkeypatch)
    promoted = promote.promote_candidate({
        "candidate_wins": True, "champion_mae": 450.0, "candidate_mae": 400.0, "improvement": 50.0})
    assert promoted is True
    assert champion.read_text() == "candidate"
    backups = list(models.glob("xgb_champion_backup_*.json"))
    assert len(backups) == 1 and backups[0].read_text() == "champion"
    assert json.loads(history.read_text())[-1]["candidate_mae"] == 400.0
