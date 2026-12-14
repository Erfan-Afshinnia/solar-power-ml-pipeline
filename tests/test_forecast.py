import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parents[1]))

from src.evaluation.robustness import H, forecast_table


def make_plant(days=3):
    """Power equals the step number, so every value shows which time step it came from."""
    times = pd.date_range("2020-06-01", periods=days * 96, freq="15min")
    step = np.arange(len(times), dtype=float)
    return times, pd.DataFrame({
        "DATE_TIME": times,
        "AC_POWER": step,
        "IRRADIATION": step,
        "MODULE_TEMPERATURE": 30.0,
        "AMBIENT_TEMPERATURE": 25.0,
    })


def test_target_is_one_hour_ahead():
    times, df = make_plant()
    f = forecast_table(df)
    now = ((f.index - times[0]) / pd.Timedelta(minutes=15)).astype(int)
    assert H == 4
    assert (f["target"].values == now + H).all()
    assert (pd.DatetimeIndex(f["target_time"]) == f.index + pd.Timedelta(hours=1)).all()


def test_inputs_use_only_past_data():
    """No input may come from after the time the forecast is made."""
    times, df = make_plant()
    f = forecast_table(df)
    now = ((f.index - times[0]) / pd.Timedelta(minutes=15)).astype(int)
    for col in [c for c in f.columns if c.startswith(("ac_", "irr_"))]:
        assert (f[col].values <= now).all(), col
