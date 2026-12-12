import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parents[1]))

from src.monitoring.generate_report import detect_drift
from src.pipeline import promote
from src.pipeline import run_pipeline as rp


# ── Drift detection (KS test) ─────────────────────────────

def test_no_drift_for_same_distribution():
    rng = np.random.default_rng(0)
    result = detect_drift(pd.Series(rng.normal(0, 1, 500)), pd.Series(rng.normal(0, 1, 500)))
    assert result["drift_detected"] is False


def test_drift_for_shifted_distribution():
    rng = np.random.default_rng(0)
    result = detect_drift(pd.Series(rng.normal(0, 1, 500)), pd.Series(rng.normal(2, 1, 500)))
    assert result["drift_detected"] is True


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
