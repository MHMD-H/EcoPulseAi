import pandas as pd
import numpy as np
import joblib
import os

# ==========================
# PATH
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pkl")

# ==========================
# LOAD MODEL (Pipeline كامل)
# ==========================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model file not found: best_model.pkl")

model = joblib.load(MODEL_PATH)

# ==========================
# VALIDATION
# ==========================
def validate(df: pd.DataFrame):

    if df.empty:
        raise ValueError("❌ Input data is empty")

    # تأكد إن timestamp موجود
    if "timestamp" not in df.columns:
        raise ValueError("❌ Missing column: timestamp")

    # تحويل timestamp
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    except:
        raise ValueError("❌ timestamp must be datetime format")

    # تأكد مفيش missing values
    if df.isnull().sum().sum() > 0:
        raise ValueError("❌ Data contains missing values")

    return df


# ==========================
# PREDICT FUNCTION
# ==========================
def predict(df: pd.DataFrame) -> pd.DataFrame:

    # 1. validation
    df = validate(df.copy())

    # 2. شيل الأعمدة اللي مش features
    X = df.drop(columns=[
        "meter_reading",   # target
        "timestamp",       # مش feature
        "building_id"      # optional
    ], errors="ignore")

    # 3. prediction (pipeline بيعمل كل حاجة)
    try:
        pred_log = model.predict(X)
    except Exception as e:
        raise ValueError(f"❌ Prediction failed: {str(e)}")

    # 4. رجّع من log
    pred = np.expm1(pred_log)

    # 5. attach output
    df["prediction"] = pred.round(2)

    # 6. output clean
    output_cols = ["timestamp", "prediction"]
    if "building_id" in df.columns:
        output_cols.insert(0, "building_id")

    return df[output_cols]


# ==========================
# RUN (Testing locally)
# ==========================
if __name__ == "__main__":

    INPUT_PATH = os.path.join(BASE_DIR, "sample_input.csv")

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError("❌ sample_input.csv not found")

    df = pd.read_csv(INPUT_PATH)

    result = predict(df)

    print("=" * 50)
    print("✅ Prediction Results:")
    print(result.tail())
    print("=" * 50)