import pandas as pd
import numpy as np
import joblib
import os

# ==========================
# PATH
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model file not found: best_model.pkl")

model = joblib.load(MODEL_PATH)

# ==========================
# REQUIRED BASIC VALIDATION
# ==========================
def validate(df):
    if "timestamp" not in df.columns:
        raise ValueError("❌ timestamp missing")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df

# ==========================
# FEATURE ENGINEERING (must match training)
# ==========================
def create_features(df):

    if "hour" not in df.columns:
        df["hour"] = df["timestamp"].dt.hour
    if "day_of_week" not in df.columns:
        df["day_of_week"] = df["timestamp"].dt.dayofweek
    if "month" not in df.columns:
        df["month"] = df["timestamp"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df

# ==========================
# PREDICT
# ==========================
def predict(df):

    df = validate(df)
    df = create_features(df)

    df = df.fillna(0)

    # 🔥 IMPORTANT FIX: align exactly with training features
    X = df.reindex(columns=model.feature_names_in_, fill_value=0)

    try:
        pred_log = model.predict(X)
    except Exception as e:
        raise ValueError(f"❌ Prediction failed: {e}")

    # inverse log transform (same as training)
    pred = np.expm1(pred_log)

    df["prediction"] = pred

    # لازم للـ backend merge
    if "building_id" not in df.columns:
        df["building_id"] = "UNKNOWN"

    return df[["timestamp", "prediction", "meter_reading", "building_id"]]


# ==========================
# TEST
# ==========================
if __name__ == "__main__":

    path = os.path.join(BASE_DIR, "sample_input.csv")

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    result = predict(df)

    print(result.tail())