"""Data checks (Pandera) for raw readings, the feature table and batch input.

The limits for the weather inputs are shared with the API request model,
so a single request and a batch file are checked the same way.
"""
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

# Accepted range of each weather input (min, max)
INPUT_LIMITS = {
    "IRRADIATION":         (0.0, 1.5),
    "MODULE_TEMPERATURE":  (0.0, 100.0),
    "AMBIENT_TEMPERATURE": (10.0, 60.0),
}


def _weather_column(name: str, coerce: bool = False) -> pa.Column:
    low, high = INPUT_LIMITS[name]
    return pa.Column(float, pa.Check.in_range(low, high), nullable=False, coerce=coerce)


def _is_datetime(value) -> bool:
    try:
        pd.Timestamp(value)
        return True
    except (ValueError, TypeError):
        return False


# One row per inverter per 15-minute step
generation_schema = pa.DataFrameSchema(
    {
        "DATE_TIME":  pa.Column(pa.DateTime, nullable=False),
        "SOURCE_KEY": pa.Column(nullable=False),
        "DC_POWER":   pa.Column(float, pa.Check.ge(0), nullable=False),
        "AC_POWER":   pa.Column(float, pa.Check.ge(0), nullable=False),
    },
    unique=["DATE_TIME", "SOURCE_KEY"],
    name="generation readings",
)

# One weather reading per 15-minute step
weather_schema = pa.DataFrameSchema(
    {
        "DATE_TIME": pa.Column(pa.DateTime, unique=True, nullable=False),
        **{name: _weather_column(name) for name in INPUT_LIMITS},
    },
    name="weather readings",
)

# The feature store: one row per time step, in time order
feature_schema = pa.DataFrameSchema(
    {
        "DATE_TIME": pa.Column(
            pa.DateTime, unique=True, nullable=False,
            checks=pa.Check(lambda s: s.is_monotonic_increasing, error="timestamps must be in time order"),
        ),
        "AC_POWER":    pa.Column(float, pa.Check.ge(0), nullable=False),
        **{name: _weather_column(name) for name in INPUT_LIMITS},
        "HOUR":        pa.Column(checks=pa.Check.in_range(0, 23), nullable=False),
        "MONTH":       pa.Column(checks=pa.Check.in_range(1, 12), nullable=False),
        "DAY_OF_YEAR": pa.Column(checks=pa.Check.in_range(1, 366), nullable=False),
        "HOUR_SIN":    pa.Column(checks=pa.Check.in_range(-1, 1), nullable=False),
        "HOUR_COS":    pa.Column(checks=pa.Check.in_range(-1, 1), nullable=False),
    },
    name="feature table",
)

# A CSV sent to POST /predict/batch
batch_input_schema = pa.DataFrameSchema(
    {
        "DATE_TIME": pa.Column(
            nullable=False,
            checks=pa.Check(_is_datetime, element_wise=True,
                            error="must be a date and time, e.g. 2020-06-01 12:00:00"),
        ),
        **{name: _weather_column(name, coerce=True) for name in INPUT_LIMITS},
    },
    name="batch input",
)


def _summarise(cases: pd.DataFrame) -> list[str]:
    """One short line per (column, check), with the first rows and an example value."""
    text = cases["failure_case"].astype(str)
    cases = cases[~text.str.startswith("TypeError(")]                 # follow-on errors of a bad value
    coerce_failed = set(cases.loc[cases["check"].astype(str).str.startswith("coerce_dtype"), "column"])
    cases = cases[~(cases["check"].astype(str).str.startswith("dtype(") & cases["column"].isin(coerce_failed))]
    lines = []
    for (column, check), group in cases.groupby(["column", "check"], sort=False, dropna=False):
        rows = [int(i) for i in group["index"].dropna().unique()[:5]]
        where = f" at row(s) {rows}, e.g. {group['failure_case'].iloc[0]!r}" if rows else ""
        lines.append(f"{column if isinstance(column, str) else 'table'}: {check}{where}")
    return lines


def validate(df: pd.DataFrame, schema: pa.DataFrameSchema) -> pd.DataFrame:
    """Check df against schema. On failure, raise ValueError listing the problems."""
    try:
        return schema.validate(df, lazy=True)
    except SchemaErrors as err:
        raise ValueError(f"Invalid {schema.name}: " + "; ".join(_summarise(err.failure_cases))) from None
