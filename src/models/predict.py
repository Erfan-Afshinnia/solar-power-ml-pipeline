# src/models/predict.py
from functools import lru_cache
from pathlib import Path

import pandas as pd
import xgboost as xgb

from src.feature_store.retrieve import get_inference_features
from src.validation.schemas import batch_input_schema, validate

_ROOT  = Path(__file__).resolve().parents[2]
_MODEL = _ROOT / "models" / "xgb_champion.json"


@lru_cache(maxsize=1)
def load_model() -> xgb.Booster:
    """Load the champion once per process; a new model arrives with a new deploy."""
    if not _MODEL.exists():
        raise FileNotFoundError(f"Model not found at {_MODEL}")
    booster = xgb.Booster()
    booster.load_model(str(_MODEL))
    return booster


def predict_single(
    irradiation: float,
    module_temperature: float,
    ambient_temperature: float,
    date_time: str,
) -> float:
    model = load_model()

    # Features come from the same code as training
    features = get_inference_features(
        irradiation=irradiation,
        module_temperature=module_temperature,
        ambient_temperature=ambient_temperature,
        date_time=date_time,
    )

    dmatrix    = xgb.DMatrix(features)
    prediction = model.predict(dmatrix)[0]
    return float(max(0.0, prediction))


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    required = {"DATE_TIME", "IRRADIATION",
                "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Same limits as a single request (src/validation/schemas.py)
    df = validate(df.copy(), batch_input_schema)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])

    results = []
    for _, row in df.iterrows():
        pred = predict_single(
            irradiation=row["IRRADIATION"],
            module_temperature=row["MODULE_TEMPERATURE"],
            ambient_temperature=row["AMBIENT_TEMPERATURE"],
            date_time=str(row["DATE_TIME"]),
        )
        results.append(round(pred, 2))

    df["PREDICTED_AC_POWER_KW"] = results
    return df
