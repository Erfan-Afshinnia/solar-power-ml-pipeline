import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parents[1]))

from src.feature_store.materialize import build_feature_dataset
from src.features.build_features import FEATURES, build_features


def make_raw(times):
    return pd.DataFrame({
        "DATE_TIME": pd.to_datetime(times),
        "IRRADIATION": [0.5] * len(times),
        "MODULE_TEMPERATURE": [40.0] * len(times),
        "AMBIENT_TEMPERATURE": [30.0] * len(times),
    })


def test_returns_model_columns_in_order():
    """Training and inference must get the same columns in the same order."""
    out = build_features(make_raw(["2020-06-01 12:00:00"]))
    assert list(out.columns) == FEATURES


def test_time_features():
    """06:00 and 18:00 sit on opposite sides of the daily circle."""
    out = build_features(make_raw(["2020-06-01 06:00:00", "2020-06-01 18:00:00"]))
    assert out["HOUR"].tolist() == [6, 18]
    assert out["MONTH"].tolist() == [6, 6]
    assert out["DAY_OF_YEAR"].tolist() == [153, 153]   # 2020 is a leap year
    assert out["HOUR_SIN"].tolist() == pytest.approx([1.0, -1.0], abs=1e-9)
    assert out["HOUR_COS"].tolist() == pytest.approx([0.0, 0.0], abs=1e-9)


def test_does_not_change_the_input():
    raw = make_raw(["2020-06-01 12:00:00"])
    before = raw.copy()
    build_features(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_feature_store_can_stop_at_a_date():
    """Used to simulate new data arriving: nothing after the cut-off may be included."""
    store = build_feature_dataset(until="2020-06-10 23:45", save=False)
    assert store["DATE_TIME"].max() == pd.Timestamp("2020-06-10 23:45")
    assert store["DATE_TIME"].is_monotonic_increasing
    assert list(store.columns[2:10]) == FEATURES
