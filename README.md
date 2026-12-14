# Solar Power Prediction & ML Pipeline

[![CI](https://github.com/Erfan-Afshinnia/solar-power-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Erfan-Afshinnia/solar-power-ml-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Docker](https://img.shields.io/badge/Docker-ready-blue)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cover_dark.png">
  <img alt="Pipeline overview: plant and weather data, feature engineering into a Parquet feature store, XGBoost training on a chronological split, champion/candidate promotion by MAE, and FastAPI serving in Docker, with weekly retraining in GitHub Actions and KS-test drift monitoring." src="assets/cover_light.png">
</picture>

**Estimates a 22-inverter solar plant's AC power from on-site weather readings, with a full MLOps loop around the model.**

- **Accuracy:** MAE **432 kW** (R² 0.993, 3.7% of mean daytime output) on a held-out final week; 3.9–5.1% error across 4 week-by-week tests.
- **Engineering:** drift-gated retraining with champion/candidate promotion, Pandera data checks, 49 tests, and CI/CD that deploys every merge to a live FastAPI service.
- **Limits:** 34 days of 2020 data from one season; the 1-hour forecast is only about 9% better than a fair baseline.

**Live API:** https://solar-power-ml-pipeline.onrender.com · [interactive docs](https://solar-power-ml-pipeline.onrender.com/docs) (free hosting: after 15 minutes without traffic, the first request takes about a minute)

## Quick start

```bash
git clone https://github.com/Erfan-Afshinnia/solar-power-ml-pipeline.git
cd solar-power-ml-pipeline
pip install -r requirements.txt
uvicorn src.api.main:app --port 8000        # API docs: http://127.0.0.1:8000/docs
```

More:

```bash
pip install pytest==9.1.1 httpx==0.29.0 && pytest tests/ -v   # 49 tests
PYTHONPATH=. python src/pipeline/simulate_new_week.py          # tune, train, then a new week arrives
PYTHONPATH=. python src/evaluation/robustness.py               # week-by-week test, second plant, 1-hour forecast
docker build -t solar-power-predictor . && docker run -p 8000:8000 solar-power-predictor
```

## Key results

| What | Result |
|---|---|
| Champion on the held-out final week (11–17 June 2020) | MAE 432 kW · R² 0.993 · 3.7% of mean daytime output |
| Compared with linear regression on weather | 48% lower MAE |
| Week-by-week test, 4 weeks (Plant 1) | MAE 447–660 kW · 3.9–5.1% of mean daytime output |
| Second plant (many inverter faults) | MAE 1,266–3,113 kW: weather cannot explain the faults |
| 1-hour-ahead forecast | 35–41% better than persistence; about 9% better than scaled persistence |

Details: [Results](#results) · [Robustness and forecasting](#robustness-and-forecasting)

## What's inside

- **Modelling:** shared feature code for training and serving, XGBoost tuned on a time-ordered validation split, week-by-week testing on two plants, a separate 1-hour-ahead forecast
- **MLOps:** KS-test drift check on weather features, drift-gated retraining, champion/candidate promotion, a simulation of new data arriving
- **Data quality:** Pandera checks on raw data, features and API input
- **Serving:** FastAPI with single and batch prediction, JSON prediction logs, Docker, live on Render
- **Engineering:** 49 tests, ruff and pre-commit, pinned dependencies, GitHub Actions CI/CD

## Model

Inputs: `IRRADIATION`, `MODULE_TEMPERATURE`, `AMBIENT_TEMPERATURE`, `HOUR`, `MONTH`, `DAY_OF_YEAR`, `HOUR_SIN`, `HOUR_COS`

The production model estimates power from weather measured at the same moment. It does not look ahead, so it is an estimate, not a forecast. The 1-hour-ahead forecast is a separate model (see [Robustness and forecasting](#robustness-and-forecasting)).

Champion: `models/xgb_champion.json`

A candidate replaces the champion only when its MAE is lower on the same chronological test set.

Settings (`models/best_params.json`) come from `src/pipeline/tune.py`. It tries 40 random settings plus the previous ones, fits each on 15 May – 1 June, and scores it on a validation period (1–5 June) that comes before the test set. The new settings had a validation MAE of 625 kW, against 750 kW for the previous ones. Details: `models/tuning_report.json`.

## Results

Test set: the last 20% of the data in time order (11–17 June 2020), scored on the 340 daytime 15-minute intervals.

| Model | MAE (kW) | RMSE (kW) | R² |
|---|---|---|---|
| **XGBoost (champion)** | **432** | **637** | **0.993** |
| Random Forest | 470 | 744 | 0.990 |
| Linear Regression (weather only) | 829 | 1,088 | 0.978 |

The champion's MAE is 3.7% of the plant's mean daytime output (11,678 kW), and 48% lower than the linear baseline. The champion was trained on data up to 5 June (see the next section); Random Forest and Linear Regression on all data before the test set. This is a single test week; across four test weeks the MAE is 447–660 kW (see below).

## New-data simulation

Run: `PYTHONPATH=. python src/pipeline/simulate_new_week.py`

Result: `data/processed/new_week_simulation.json`

The data is fixed, so this script plays one week of new data arriving:

1. **Before:** the feature store holds data up to 10 June. Settings are tuned and the first champion is trained (on 15 May – 5 June).
2. **The week of 11–17 June arrives.** The drift check compares its weather with the champion's training weather. All 3 weather features drift (KS test, p ≤ 0.011), so retraining is triggered.
3. **Candidate vs champion.** The candidate is trained on data up to 11 June 09:15. On the newest data (11 June 09:30 – 17 June), which neither model has seen, the champion has MAE 431.7 kW and the candidate 436.0 kW. The candidate is not better, so the champion is kept.

Retraining with the extra days did not help on this week, and the promotion rule stopped a worse model from replacing the champion.

## Robustness and forecasting

Run: `PYTHONPATH=. python src/evaluation/robustness.py`

Results: `data/processed/weekly_estimation_results.csv`, `data/processed/forecast_1h_results.csv`

![Week-by-week test, second plant and 1-hour forecast](data/processed/robustness_and_forecast.png)

**Week-by-week test.** Four 7-day test weeks (21 May – 17 June 2020). For each week, the model is trained only on the data before it.

| Test week starting | Plant 1 MAE (kW) | Plant 1 R² | Plant 2 MAE (kW) | Plant 2 R² |
|---|---|---|---|---|
| 21 May | 582 | 0.990 | 3,113 | 0.35 |
| 28 May | 637 | 0.987 | 2,653 | 0.61 |
| 04 Jun | 660 | 0.982 | 1,540 | 0.79 |
| 11 Jun | 447 | 0.992 | 1,266 | 0.80 |

Plant 1 stays at 3.9–5.1% of mean daytime output in every week. Plant 2 is worse because of inverter faults: 15% of its daylight inverter readings show zero output (Plant 1: 0.2%), which weather data cannot explain.

The settings were tuned on data up to 5 June, so the first three test weeks overlap the tuning period and may look slightly better than they really are. The week of 11 June is fully clean.

**1-hour-ahead forecast (Plant 1).** Uses only readings up to the current time, with no weather forecast. Daytime MAE (kW):

| Test week starting | Forecast | Scaled persistence | Same time yesterday | Persistence |
|---|---|---|---|---|
| 21 May | **2,856** | 3,398 | 3,290 | 4,760 |
| 28 May | 2,966 | **2,962** | 3,937 | 4,571 |
| 04 Jun | **2,963** | 3,471 | 3,902 | 5,048 |
| 11 Jun | **2,692** | 2,775 | 3,560 | 4,289 |

The forecast beats persistence and same-time-yesterday in every week, with 35–41% lower error than persistence. Against scaled persistence (power now times the usual change over the next hour), it is about 9% better on average over 5 random seeds, and about even in the week of 28 May.

**Limits.** 34 days of data from one season (May–June 2020). The forecast has no weather forecast as input; a day-ahead forecast would need one.

## API

`GET /health` · `GET /version` · `POST /predict` · `POST /predict/batch`

Try the live API:

```bash
curl -X POST https://solar-power-ml-pipeline.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"irradiation": 0.8, "module_temperature": 45.0, "ambient_temperature": 32.0, "date_time": "2020-06-01 12:00:00"}'
```

Response from the current champion:

```json
{"predicted_ac_power_kw": 22243.51, "date_time": "2020-06-01 12:00:00", "irradiation": 0.8, "status": "success"}
```

Docs: https://solar-power-ml-pipeline.onrender.com/docs (locally: `http://127.0.0.1:8000/docs`)

## Data validation and logging

Data rules live in `src/validation/schemas.py` (Pandera):

| Data | Rules |
|---|---|
| Raw generation readings | no missing values, power ≥ 0, one reading per inverter per time step |
| Raw weather readings | no missing values, one reading per time step, values within the input limits |
| Feature table | time steps unique and in time order, features within their ranges |
| Batch file sent to the API | numbers and dates readable, values within the input limits |

Input limits: irradiation 0–1.5, module temperature 0–100 °C, ambient temperature 10–60 °C. The API's single-request checks use the same limits, so `/predict` and `/predict/batch` accept the same values.

The feature store build and the robustness script stop with a clear message when data breaks a rule, for example:

```
Invalid weather readings: IRRADIATION: in_range(0.0, 1.5) at row(s) [1], e.g. 2.0; AMBIENT_TEMPERATURE: not_nullable at row(s) [3], e.g. nan
```

Every request to the API writes one JSON line to the server log (on Render: the service's Logs page): predictions with their inputs, result and response time, and rejected requests with the reason.

```json
{"time": "2026-12-14T09:56:48+00:00", "event": "prediction", "git_sha": "…", "endpoint": "/predict", "inputs": {"irradiation": 0.8, "module_temperature": 45.0, "ambient_temperature": 32.0, "date_time": "2020-06-01 12:00:00"}, "predicted_ac_power_kw": 22243.51, "latency_ms": 43.8}
{"time": "2026-12-14T09:56:48+00:00", "event": "rejected", "git_sha": "…", "endpoint": "/predict", "status": 422, "reasons": ["irradiation: Input should be less than or equal to 1.5"]}
```

## Testing

49 tests cover:

- **Prediction:** daytime and night-time outputs, non-negative values, batch prediction, missing columns
- **Features:** column order shared by training and inference, time features, a feature store that stops at a date
- **Retraining:** KS drift detection on weather features only (a change of dates alone is not drift), the drift gate and the `--force` option, champion promotion only when MAE improves (with backup)
- **Tuning:** fit and validation data always come before the test set
- **Validation:** the real data of both plants passes; negative power, duplicates, missing values, out-of-range values, text in number columns and bad dates are caught; the API and batch checks use the same limits
- **API:** `/health`, `/version`, `/predict` (including out-of-range input), `/predict/batch` (CSV in and out, missing columns, out-of-range rows, non-CSV files), and the JSON log lines for predictions, batches and rejected requests
- **Forecast:** the target is 1 hour ahead and every input comes from the past

Run: `pip install -r requirements.txt pytest==9.1.1 httpx==0.29.0 && pytest tests/ -v`

Dependencies are pinned in `requirements.txt` and tested on Python 3.13.

Code checks: `ruff check .` (settings in `pyproject.toml`). CI runs it on every change. To run it before each commit, plus YAML, TOML, merge-conflict and large-file checks: `pip install pre-commit==4.7.0 && pre-commit install`.

## Docker

`docker build -t solar-power-predictor .`

`docker run -p 8000:8000 solar-power-predictor`

## Deployment

On every push to `main`, CI (`.github/workflows/ci.yml`):

1. runs the tests,
2. builds the Docker image and checks that the API starts,
3. pushes the image to GitHub Container Registry (`ghcr.io/erfan-afshinnia/solar-power-ml-pipeline`, tagged with the commit and `latest`),
4. tells Render to deploy that exact image (free plan, defined in `render.yaml`),
5. waits until the live API's `GET /version` reports the new commit, then makes one real prediction on it.

The image uses the CPU-only XGBoost build. The API uses about 230 MB of memory; Render's free plan has 512 MB. The free plan stops the service after 15 minutes without traffic, so the first request after a pause can take about a minute.

## CI/CD

GitHub Actions validates tests, Docker build, and API health. Scheduled retraining first updates the drift report, and trains a candidate only when at least 50% of the weather features (irradiation, module and ambient temperature) show drift (KS test, p < 0.05). The candidate is evaluated against the champion and promoted only when MAE improves. A manual run can skip the drift check with the `force` option (`python src/pipeline/run_pipeline.py --force` locally).

The drift check compares `data/processed/current_data.csv` (the newest data) with `data/processed/reference_data.csv` (the champion's training data). The new-data simulation writes both files. After that they stay fixed, so the weekly job gives the same answer every week until new data is added.

## Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · Pandera · FastAPI · Streamlit · PyArrow · pytest · ruff · pre-commit · Docker · GitHub Actions · GitHub Container Registry · Render

## Dataset

Solar Power Generation Data: https://www.kaggle.com/datasets/anikannal/solar-power-generation-data

The full files for both plants (22 inverters each, 15-minute readings, 15 May – 17 June 2020) are included in `data/raw/`. Plant 1 trains the production model; Plant 2 is used in the robustness test.

## Author

**Erfan Afshinnia** · [GitHub](https://github.com/Erfan-Afshinnia)