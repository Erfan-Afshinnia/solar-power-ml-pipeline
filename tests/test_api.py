import io
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

sys.path.append(str(Path(__file__).parents[1]))

from src.api.main import app

client = TestClient(app)

SUNNY_NOON = {
    "irradiation": 0.8,
    "module_temperature": 45.0,
    "ambient_temperature": 32.0,
    "date_time": "2020-06-01 12:00:00",
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_version(monkeypatch):
    monkeypatch.setenv("GIT_SHA", "abc123")
    response = client.get("/version")
    assert response.status_code == 200
    assert response.json() == {"git_sha": "abc123", "model": "xgb_champion.json"}


def test_predict():
    response = client.post("/predict", json=SUNNY_NOON)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["predicted_ac_power_kw"] > 1_000


def test_predict_rejects_out_of_range_input():
    response = client.post("/predict", json={**SUNNY_NOON, "irradiation": 5.0})
    assert response.status_code == 422


def test_batch_returns_csv_with_predictions():
    csv = (
        "DATE_TIME,IRRADIATION,MODULE_TEMPERATURE,AMBIENT_TEMPERATURE\n"
        "2020-06-01 12:00:00,0.8,45.0,32.0\n"
        "2020-06-01 00:00:00,0.0,22.0,20.0\n"
    )
    response = client.post("/predict/batch", files={"file": ("input.csv", csv, "text/csv")})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    out = pd.read_csv(io.StringIO(response.text))
    assert len(out) == 2
    assert out["PREDICTED_AC_POWER_KW"].iloc[0] > 1_000
    assert out["PREDICTED_AC_POWER_KW"].iloc[1] < 500


def test_batch_rejects_missing_columns():
    csv = "DATE_TIME,IRRADIATION\n2020-06-01 12:00:00,0.8\n"
    response = client.post("/predict/batch", files={"file": ("input.csv", csv, "text/csv")})
    assert response.status_code == 400
    assert "Missing required columns" in response.json()["detail"]


def test_batch_rejects_non_csv_file():
    response = client.post("/predict/batch", files={"file": ("input.txt", "hello", "text/plain")})
    assert response.status_code == 400
