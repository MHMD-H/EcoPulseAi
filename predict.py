import pandas as pd
import numpy as np
import joblib
import os

# ==========================
# PATH
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================
# Load Model
# ==========================
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model file not found: best_model.pkl")

model = joblib.load(MODEL_PATH)

# ==========================
# Required Columns
# ==========================
REQUIRED_COLUMNS = [
    "timestamp",
    "meter","site_id","primary_use","square_feet",
    "air_temperature","cloud_coverage","dew_temperature",
    "precip_depth_1_hr","sea_level_pressure",
    "wind_direction","wind_speed","building_age",
    "hour","day_of_week","month",
    "is_weekend","is_working_hour","occupancy_rate",
    "meter_reading"
]

# ==========================
# Validation (خففناه)
# ==========================
def validate(df):

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"❌ Missing columns: {missing}")

    if not np.issubdtype(df["timestamp"].dtype, np.datetime64):
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # بدل ما نكراش
    if len(df) < 168:
        print("⚠️ Warning: not enough rows for lag features (using approximation)")

# ==========================
# Lag Features (Safe Version)
# ==========================
def create_lags(df):

    df = df.sort_values("timestamp")

    df["lag_1"] = df["meter_reading"].shift(1)
    df["lag_24"] = df["meter_reading"].shift(24)
    df["lag_168"] = df["meter_reading"].shift(168)

    df["rolling_mean_24"] = df["meter_reading"].rolling(24).mean()
    df["rolling_std_24"] = df["meter_reading"].rolling(24).std()

    return df

# ==========================
# Feature Engineering
# ==========================
def create_features(df):

    # Missing flags
    df["air_temperature_missing"] = df["air_temperature"].isna().astype(int)
    df["dew_temperature_missing"] = df["dew_temperature"].isna().astype(int)
    df["sea_level_pressure_missing"] = df["sea_level_pressure"].isna().astype(int)
    df["wind_speed_missing"] = df["wind_speed"].isna().astype(int)
    df["wind_direction_missing"] = df["wind_direction"].isna().astype(int)
    df["cloud_coverage_missing"] = df["cloud_coverage"].isna().astype(int)

    # Time features
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Interaction features
    df["temp_x_occupancy"] = df["air_temperature"] * df["occupancy_rate"]
    df["sqft_x_occupancy"] = df["square_feet"] * df["occupancy_rate"]
    df["age_x_meter"] = df["building_age"] * df["meter"]
    df["humidity_x_temperature"] = df["dew_temperature"] * df["air_temperature"]

    return df

# ==========================
# Predict Function
# ==========================
def predict(df):

    validate(df)

    if len(df) >= 168:
        df = create_lags(df)
    else:
        print("⚠️ Using simplified mode (no lag features)")
    df = create_features(df)

    #  بدل dropna → fill
    df = df.fillna(0)
    X = df.drop(columns=[
        "meter_reading",
        "timestamp",
        "meter_reading_log",
        "building_id"
    ], errors="ignore")
    print("Columns going into model:")
    print(X.columns.tolist())

    print("Any NaN?")
    print(X.isna().sum().sum())
    try:
        pred_log = model.predict(X)
    except Exception as e:
        raise ValueError(f"❌ Prediction failed: {str(e)}")

    pred = np.expm1(pred_log)

    df["prediction"] = pred

    return df[["timestamp", "prediction"]]

# ==========================
# Run
# ==========================
if __name__ == "__main__":

    INPUT_PATH = os.path.join(BASE_DIR, "sample_input.csv")

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError("❌ sample_input.csv not found")

    df = pd.read_csv(INPUT_PATH)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    result = predict(df)

    print("=" * 50)
    print(result.tail())
    print("=" * 50)