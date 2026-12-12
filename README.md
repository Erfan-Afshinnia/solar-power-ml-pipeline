# Solar Power Prediction & ML Pipeline

[![CI](https://github.com/Erfan-Afshinnia/solar-power-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Erfan-Afshinnia/solar-power-ml-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Docker](https://img.shields.io/badge/Docker-ready-blue)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cover_dark.png">
  <img alt="Pipeline overview: plant and weather data, feature engineering into a Parquet feature store, XGBoost training on a chronological split, champion/candidate promotion by MAE, and FastAPI serving in Docker, with weekly retraining in GitHub Actions and KS-test drift monitoring." src="assets/cover_light.png">
</picture>

End-to-end ML pipeline for predicting solar plant AC power from weather and time-based features.

## Features

Shared feature engineering, XGBoost training, chronological evaluation, week-by-week (walk-forward) testing on two plants, 1-hour-ahead forecasting, KS-test drift detection, drift-gated retraining, candidate/champion promotion, FastAPI inference, batch prediction, Docker, pytest, and GitHub Actions.

## Model

Inputs: `IRRADIATION`, `MODULE_TEMPERATURE`, `AMBIENT_TEMPERATURE`, `HOUR`, `MONTH`, `DAY_OF_YEAR`, `HOUR_SIN`, `HOUR_COS`

Champion: `models/xgb_champion.json`

A candidate replaces the champion only when its MAE is lower on the same chronological test set.

## Results

Test set: the last 20% of the data in time order (11–17 June 2020), scored on the 340 daytime 15-minute intervals.

| Model | MAE (kW) | RMSE (kW) | R² |
|---|---|---|---|
| **XGBoost (champion)** | **461** | **696** | **0.991** |
| Random Forest | 470 | 744 | 0.990 |
| Linear Regression (weather only) | 829 | 1,088 | 0.978 |

The champion's MAE is 3.9% of the plant's mean daytime output (11,678 kW), and 44% lower than the linear baseline.

## Robustness and forecasting

Run: `PYTHONPATH=. python src/evaluation/robustness.py`

Results: `data/processed/weekly_estimation_results.csv`, `data/processed/forecast_1h_results.csv`

![Week-by-week test, second plant and 1-hour forecast](data/processed/robustness_and_forecast.png)

**Week-by-week test.** Four 7-day test weeks (21 May – 17 June 2020). For each week, the model is trained only on the data before it.

| Test week starting | Plant 1 MAE (kW) | Plant 1 R² | Plant 2 MAE (kW) | Plant 2 R² |
|---|---|---|---|---|
| 21 May | 652 | 0.987 | 2,938 | 0.41 |
| 28 May | 718 | 0.983 | 2,612 | 0.61 |
| 04 Jun | 718 | 0.981 | 1,824 | 0.71 |
| 11 Jun | 440 | 0.992 | 1,258 | 0.78 |

Plant 1 stays at 3.9–5.8% of mean daytime output in every week. Plant 2 is worse because of inverter faults: 15% of its daylight inverter readings show zero output (Plant 1: 0.2%), which weather data cannot explain.

**1-hour-ahead forecast (Plant 1).** Uses only readings up to the current time, with no weather forecast. Daytime MAE (kW):

| Test week starting | Forecast | Scaled persistence | Same time yesterday | Persistence |
|---|---|---|---|---|
| 21 May | **2,755** | 3,398 | 3,290 | 4,760 |
| 28 May | **2,926** | 2,962 | 3,937 | 4,571 |
| 04 Jun | **2,945** | 3,471 | 3,902 | 5,048 |
| 11 Jun | **2,714** | 2,775 | 3,560 | 4,289 |

The forecast beats persistence and same-time-yesterday in every week, with 36–42% lower error than persistence. Against scaled persistence (power now times the usual change over the next hour), it is about 9% better on average over 5 random seeds, and about even in the week of 28 May.

**Limits.** 34 days of data from one season (May–June 2020). The forecast has no weather forecast as input; a day-ahead forecast would need one.

## API

`GET /health` · `POST /predict` · `POST /predict/batch`

Example input: `irradiation=0.8, module_temperature=45.0, ambient_temperature=32.0, date_time="2020-06-01 12:00:00"`

Current champion output for this example: **22414.75 kW**

Docs: `http://127.0.0.1:8000/docs`

## Testing

Five prediction tests cover daytime prediction, night-time behaviour, non-negative outputs, batch prediction, and missing-column validation.

Run: `pytest tests/ -v`

## Docker

`docker build -t solar-power-predictor .`

`docker run -p 8000:8000 solar-power-predictor`

## CI/CD

GitHub Actions validates tests, Docker build, and API health. Scheduled retraining first updates the drift report, and trains a candidate only when at least 50% of the features show drift (KS test, p < 0.05). The candidate is evaluated against the champion and promoted only when MAE improves. A manual run can skip the drift check with the `force` option (`python src/pipeline/run_pipeline.py --force` locally).

The drift check compares `data/processed/current_data.csv` with the training-period data in `data/processed/reference_data.csv`. In this demo `current_data.csv` is fixed, so the gate gives the same answer every week until new data is added there.

## Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · FastAPI · Streamlit · PyArrow · pytest · Docker · GitHub Actions

## Dataset

Solar Power Generation Data: https://www.kaggle.com/datasets/anikannal/solar-power-generation-data

The full files for both plants (22 inverters each, 15-minute readings, 15 May – 17 June 2020) are included in `data/raw/`. Plant 1 trains the production model; Plant 2 is used in the robustness test.

## Author

**Erfan Afshinnia** · [GitHub](https://github.com/Erfan-Afshinnia)