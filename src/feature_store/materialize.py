from pathlib import Path

import pandas as pd

from src.features.build_features import build_features
from src.validation.schemas import feature_schema, generation_schema, validate, weather_schema

_ROOT    = Path(__file__).resolve().parents[2]
_GEN     = _ROOT / "data" / "raw" / "Plant_1_Generation_Data.csv"
_WEATHER = _ROOT / "data" / "raw" / "Plant_1_Weather_Sensor_Data.csv"
_OUT_DIR = _ROOT / "feature_repo" / "data"
_PARQUET = _OUT_DIR / "features.parquet"


def build_feature_dataset(until: str | None = None, save: bool = True) -> pd.DataFrame:
    """Build the feature dataset and save it as parquet.

    until: keep only readings up to this time (e.g. "2020-06-10 23:45").
           Used to simulate new data arriving over time.
    save:  write the parquet file (False returns the data only).
    """
    print("── Building feature dataset ─────────────────────")

    gen     = pd.read_csv(_GEN)
    weather = pd.read_csv(_WEATHER)

    gen["DATE_TIME"]     = pd.to_datetime(
        gen["DATE_TIME"], format="%d-%m-%Y %H:%M"
    )
    weather["DATE_TIME"]  = pd.to_datetime(weather["DATE_TIME"])

    # Stop here if the raw data breaks a rule (src/validation/schemas.py)
    validate(gen, generation_schema)
    validate(weather, weather_schema)

    gen_agg = (gen.groupby("DATE_TIME")
                  .agg(AC_POWER=("AC_POWER", "sum"))
                  .reset_index())
    
    df = pd.merge(
        gen_agg,
        weather[["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]],
        on="DATE_TIME", how="inner"
    )
    if until is not None:
        df = df[df["DATE_TIME"] <= pd.Timestamp(until)].reset_index(drop=True)

    # Build model features using the shared feature-engineering pipeline
    features = build_features(df)

    df = pd.concat(
    [df[["DATE_TIME", "AC_POWER"]], features],
    axis=1
    )

    # Required Feast Columns
    # event_timestamp: when the feature was observed
    # plant_id: entity identifier
    df["event_timestamp"] = df["DATE_TIME"].dt.tz_localize("UTC")
    df["plant_id"]        = 1  # single plant

    validate(df, feature_schema)

    print(f"✅ Feature dataset: {len(df)} rows × {len(df.columns)} cols "
          f"({df['DATE_TIME'].min()} to {df['DATE_TIME'].max()})")

    # ── Save as parquet ───────────────────────────────────
    if save:
        _OUT_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(_PARQUET, index=False)
        print(f"✅ Saved → {_PARQUET}")
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the feature store.")
    parser.add_argument("--until", help="Keep readings up to this time, e.g. '2020-06-10 23:45'.")
    build_feature_dataset(until=parser.parse_args().until)