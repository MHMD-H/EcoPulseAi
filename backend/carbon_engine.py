import pandas as pd
import numpy as np

# =========================================
# CONFIG
# =========================================
# Illustrative factors in kg CO2 per kWh; not location-specific measurements.
EMISSION_FACTORS = {
    0: 0.4,   # electricity
    1: 0.25,  # chilled water
    2: 0.3,   # steam
    3: 0.2    # hot water
}

REQUIRED_COLUMNS = [
    "timestamp",
    "meter_reading",
    "meter",
    "building_id"
]


# =========================================
# VALIDATION
# =========================================
def validate(df: pd.DataFrame):

    if df.empty:
        raise ValueError("❌ Data is empty")

    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"❌ Missing column: {col}")

    # timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

    if df["timestamp"].isna().any():
        raise ValueError("❌ Invalid timestamp values")

    return df


# =========================================
# CO2 CALCULATION
# =========================================
def calculate_co2(df: pd.DataFrame):

    df = df.copy()

    # emission factor per meter
    df["emission_factor"] = df["meter"].map(EMISSION_FACTORS)

    df["CO2"] = df["meter_reading"] * df["emission_factor"]
    if "prediction" in df:
        df["forecast_CO2"] = df["prediction"] * df["emission_factor"]

    return df


# =========================================
# INTENSITY METRICS
# =========================================
def calculate_intensity(df: pd.DataFrame):

    df = df.copy()

    space = df.get("square_feet", pd.Series(np.nan, index=df.index))
    occupancy = df.get("occupancy_rate", pd.Series(np.nan, index=df.index))
    df["CO2_per_sqft"] = df["CO2"] / space.where(space > 0)
    df["CO2_per_occupancy_rate"] = df["CO2"] / occupancy.where(occupancy > 0)

    return df


# =========================================
# AGGREGATIONS
# =========================================
def aggregate_metrics(df: pd.DataFrame):

    df = df.copy()

    # per building
    co2_building = (
        df.groupby("building_id")["CO2"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"CO2": "total_CO2"})
    )

    # trend (daily)
    df["date"] = df["timestamp"].dt.date

    co2_trend = (
        df.groupby("date")["CO2"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"CO2": "daily_CO2"})
    )

    return co2_building, co2_trend


# =========================================
# MAIN PIPELINE
# =========================================
def carbon_pipeline(df: pd.DataFrame):

    # 1. validation
    df = validate(df)

    # 2. CO2
    df = calculate_co2(df)

    # 3. intensity
    df = calculate_intensity(df)

    # 4. aggregation
    co2_building, co2_trend = aggregate_metrics(df)

    return df, co2_building, co2_trend
