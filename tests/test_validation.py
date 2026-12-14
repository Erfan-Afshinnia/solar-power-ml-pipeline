import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parents[1]))

from src.api.main import PredictionRequest
from src.feature_store.materialize import build_feature_dataset
from src.validation.schemas import (
    INPUT_LIMITS,
    batch_input_schema,
    feature_schema,
    generation_schema,
    validate,
    weather_schema,
)

RAW = Path(__file__).parents[1] / "data" / "raw"
DATE_FORMATS = {1: "%d-%m-%Y %H:%M", 2: "%Y-%m-%d %H:%M:%S"}


def load_raw(plant: int):
    gen = pd.read_csv(RAW / f"Plant_{plant}_Generation_Data.csv")
    weather = pd.read_csv(RAW / f"Plant_{plant}_Weather_Sensor_Data.csv")
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format=DATE_FORMATS[plant])
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"])
    return gen, weather


# ── Raw data ──────────────────────────────────────────────

@pytest.mark.parametrize("plant", [1, 2])
def test_real_raw_data_passes(plant):
    gen, weather = load_raw(plant)
    validate(gen, generation_schema)
    validate(weather, weather_schema)


def test_bad_generation_rows_are_caught():
    gen, _ = load_raw(1)
    bad = gen.head(5).copy()
    bad.loc[1, "AC_POWER"] = -3.0          # negative power
    bad.loc[2] = bad.loc[0]                # same inverter twice at one time
    with pytest.raises(ValueError) as err:
        validate(bad, generation_schema)
    assert "AC_POWER" in str(err.value) and "uniqueness" in str(err.value)


def test_bad_weather_rows_are_caught():
    _, weather = load_raw(1)
    bad = weather.head(5).copy()
    bad.loc[1, "IRRADIATION"] = 2.0                       # above the limit
    bad.loc[3, "AMBIENT_TEMPERATURE"] = None              # missing value
    bad.loc[4, "DATE_TIME"] = bad.loc[0, "DATE_TIME"]     # duplicate time step
    with pytest.raises(ValueError) as err:
        validate(bad, weather_schema)
    message = str(err.value)
    assert "IRRADIATION" in message and "AMBIENT_TEMPERATURE" in message and "DATE_TIME" in message


# ── Feature table ─────────────────────────────────────────

def test_feature_table_passes_and_must_be_in_time_order():
    store = build_feature_dataset(save=False)
    validate(store, feature_schema)
    with pytest.raises(ValueError, match="time order"):
        validate(store.sample(frac=1, random_state=0), feature_schema)


# ── Batch input ───────────────────────────────────────────

def test_good_batch_passes():
    batch = pd.DataFrame({"DATE_TIME": ["2020-06-01 12:00:00"], "IRRADIATION": [0.8],
                          "MODULE_TEMPERATURE": [45], "AMBIENT_TEMPERATURE": [32.0]})
    validate(batch, batch_input_schema)


@pytest.mark.parametrize("column, value", [
    ("AMBIENT_TEMPERATURE", 5.0),       # below the limit
    ("IRRADIATION", "abc"),             # not a number
    ("DATE_TIME", "yesterday"),         # not a date
    ("MODULE_TEMPERATURE", None),       # missing
])
def test_bad_batch_values_are_caught(column, value):
    batch = pd.DataFrame({"DATE_TIME": ["2020-06-01 12:00:00", "2020-06-01 13:00:00"], "IRRADIATION": [0.8, 0.7],
                          "MODULE_TEMPERATURE": [45.0, 44.0], "AMBIENT_TEMPERATURE": [32.0, 31.0]}, dtype=object)
    batch.loc[1, column] = value
    with pytest.raises(ValueError, match=column):
        validate(batch, batch_input_schema)


def test_api_and_batch_share_the_same_limits():
    fields = PredictionRequest.model_fields
    for api_name, column in [("irradiation", "IRRADIATION"), ("module_temperature", "MODULE_TEMPERATURE"),
                             ("ambient_temperature", "AMBIENT_TEMPERATURE")]:
        limits = {type(m).__name__: getattr(m, type(m).__name__.lower()) for m in fields[api_name].metadata}
        assert (limits["Ge"], limits["Le"]) == INPUT_LIMITS[column]
