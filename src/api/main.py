import io
import json
import logging
import os
import time
from datetime import UTC, datetime
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.models.predict import predict_batch, predict_single
from src.validation.schemas import INPUT_LIMITS

app = FastAPI(
    title= "Solar Power Output Predictor",
    description= "Predict AC power output (kW) from solar plant sensor readings.",
    version= "1.0.0"
)

# ── Prediction log: one JSON line per request, written to the server log ──
logger = logging.getLogger("solar_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_event(event: str, **fields) -> None:
    logger.info(json.dumps({
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "event": event,
        "git_sha": os.getenv("GIT_SHA", "unknown"),
        **fields,
    }, default=str))


def _limit(name: str, example: float):
    low, high = INPUT_LIMITS[name]
    return Field(..., ge=low, le=high, examples=[example])


# Request & Response schemas (limits shared with batch input checks)
class PredictionRequest(BaseModel):
    irradiation:            float = _limit("IRRADIATION", 0.8)
    module_temperature:     float = _limit("MODULE_TEMPERATURE", 45.0)
    ambient_temperature:    float = _limit("AMBIENT_TEMPERATURE", 32.0)
    date_time:              str   = Field(..., examples=["2020-06-01 12:00:00"])

class PredictionResponse(BaseModel):
    predicted_ac_power_kw: float
    date_time:             str
    irradiation:           float
    status:                str


@app.exception_handler(RequestValidationError)
async def log_rejected_request(request: Request, exc: RequestValidationError):
    """Log requests rejected by input checks, then answer as FastAPI normally does (422)."""
    reasons = [f"{'.'.join(str(part) for part in err['loc'][1:])}: {err['msg']}" for err in exc.errors()]
    log_event("rejected", endpoint=request.url.path, status=422, reasons=reasons)
    return await request_validation_exception_handler(request, exc)


# Routes
@app.get("/")
def root():
    return {"message": "Solar Power Predictor API is running"}

@app.get("/health")
def health():
    return{"status": "ok"}

@app.get("/version")
def version():
    """Which commit and model this server runs. CI uses it to check a deploy went live."""
    return {"git_sha": os.getenv("GIT_SHA", "unknown"), "model": "xgb_champion.json"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    start = time.perf_counter()
    try:
        power = round(predict_single(
            irradiation=request.irradiation,
            module_temperature=request.module_temperature,
            ambient_temperature=request.ambient_temperature,
            date_time=request.date_time
        ), 2)
    except Exception as e:  # noqa: BLE001 - API boundary: log any failure, answer 500
        log_event("error", endpoint="/predict", status=500, inputs=request.model_dump(), error=str(e))
        raise HTTPException(status_code=500, detail=str(e))

    log_event("prediction", endpoint="/predict", inputs=request.model_dump(),
              predicted_ac_power_kw=power, latency_ms=round((time.perf_counter() - start) * 1000, 1))
    return PredictionResponse(
        predicted_ac_power_kw=power,
        date_time= request.date_time,
        irradiation=request.irradiation,
        status="success",
    )

@app.post("/predict/batch")
async def predict_batch_endpoint(file: Annotated[UploadFile, File()]):
    """
    Accept a CSV file and return predictions for all rows.
    Required CSV columns:
    DATE_TIME, IRRADIATION, MODULE_TEMPERATURE, AMBIENT_TEMPERATURE
    """
    start = time.perf_counter()

    # Validate file type
    if not file.filename.endswith(".csv"):
        log_event("rejected", endpoint="/predict/batch", status=400, reasons=["Only CSV files are accepted."])
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are accepted."
        )
    try:
        # Read uploaded CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))

        # Run batch prediction (checks every row first)
        result_df = predict_batch(df)

        # Convert result to CSV for download
        output = io.StringIO()
        result_df.to_csv(output, index=False)
        output.seek(0)
    except ValueError as e:
        log_event("rejected", endpoint="/predict/batch", status=400, reasons=[str(e)])
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001 - API boundary: log any failure, answer 500
        log_event("error", endpoint="/predict/batch", status=500, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))

    predictions = result_df["PREDICTED_AC_POWER_KW"]
    log_event("batch_prediction", endpoint="/predict/batch", rows=len(result_df),
              predicted_kw_min=float(predictions.min()), predicted_kw_max=float(predictions.max()),
              predicted_kw_mean=round(float(predictions.mean()), 2),
              latency_ms=round((time.perf_counter() - start) * 1000, 1))
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type= "text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=predictions.csv"
        }
    )
