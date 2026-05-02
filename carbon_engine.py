import pandas as pd
import numpy as np

# =========================================
# CONFIG
# =========================================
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
    "square_feet",
    "occupancy_rate",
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
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if df["timestamp"].isnull().sum() > 0:
        raise ValueError("❌ Invalid timestamp values")

    return df


# =========================================
# CO2 CALCULATION
# =========================================
def calculate_co2(df: pd.DataFrame):

    df = df.copy()

    # emission factor per meter
    df["emission_factor"] = df["meter"].map(EMISSION_FACTORS)

    # fallback لو فيه meter مش معروف
    df["emission_factor"] = df["emission_factor"].fillna(0.3)

    # CO2
    df["CO2"] = df["meter_reading"] * df["emission_factor"]

    return df


# =========================================
# INTENSITY METRICS
# =========================================
def calculate_intensity(df: pd.DataFrame):

    df = df.copy()

    df["CO2_per_sqft"] = df["CO2"] / (df["square_feet"] + 1e-6)

    df["CO2_per_occupancy"] = df["CO2"] / df["occupancy_rate"].replace(0, 0.1)

    return df


# =========================================
# AGGREGATIONS
# =========================================
def aggregate_metrics(df: pd.DataFrame):

    df = df.copy()

    # per building
    co2_building = (
        df.groupby("building_id")["CO2"]
        .sum()
        .reset_index()
        .rename(columns={"CO2": "total_CO2"})
    )

    # trend (daily)
    df["date"] = df["timestamp"].dt.date

    co2_trend = (
        df.groupby("date")["CO2"]
        .sum()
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


# =========================================
# RUN (LOCAL TEST)
# =========================================
if __name__ == "_main_":

    df = pd.read_csv("data.csv")

    df_final, co2_building, co2_trend = carbon_pipeline(df)

    # save
    df_final.to_csv("carbon_data.csv", index=False)
    co2_building.to_csv("co2_per_building.csv", index=False)
    co2_trend.to_csv("co2_trend.csv", index=False)

    print("✅ Carbon Engine (Production Ready)")