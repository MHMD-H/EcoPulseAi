import pandas as pd
import numpy as np
import joblib
import os
import hashlib
import json
from pathlib import Path
from sklearn.compose import TransformedTargetRegressor
from ml.models import HistoricalBaseline, predict_values
from ml.raw_data import create_features

# ==========================
# PATH
# ==========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = Path(BASE_DIR) / "models"


def load_selected_model(directory=MODEL_DIR):
    directory = Path(directory)
    selection = directory / "selection.json"
    if not selection.is_file():
        raise FileNotFoundError("Model selection manifest is missing")
    manifest = json.loads(selection.read_text(encoding="utf8"))
    artifact = directory / manifest["artifact"]
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["artifact_sha256"]:
        raise ValueError("Selected model artifact hash does not match the manifest")
    estimator = joblib.load(artifact)
    if not isinstance(estimator, (TransformedTargetRegressor, HistoricalBaseline)):
        raise ValueError("Selected artifact is not a supported current model")
    if list(estimator.feature_names_in_) != manifest["features"]:
        raise ValueError("Selected model feature schema does not match the manifest")
    return estimator


model = load_selected_model()

# ==========================
# REQUIRED BASIC VALIDATION
# ==========================
def validate(df):
    if "timestamp" not in df.columns:
        raise ValueError("❌ timestamp missing")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamp")
    return df

# ==========================
# PREDICT
# ==========================
def predict(df):

    df = validate(df)
    df = create_features(df)

    missing = set(model.feature_names_in_) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required features: {sorted(missing)}")
    X = df.loc[:, model.feature_names_in_]

    try:
        pred = predict_values(model, X)
    except Exception as e:
        raise ValueError(f"❌ Prediction failed: {e}")

    df["prediction"] = pred

    return df[["timestamp", "prediction", "meter_reading", "building_id", "meter"]]


# ==========================
# TEST
# ==========================
if __name__ == "__main__":

    path = os.path.join(BASE_DIR, "data", "samples", "sample_input.csv")

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    result = predict(df)

    print(result.tail())

    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )

    y_true = result["meter_reading"]
    y_pred = result["prediction"]

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    denominator = np.abs(y_true).sum()
    wape = np.abs(y_true - y_pred).sum() / denominator * 100 if denominator else np.nan

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    print(f"MAE                 : {mae:.4f}")
    print(f"RMSE                : {rmse:.4f}")
    print(f"R2 Score            : {r2:.4f}")
    print(f"WAPE                : {wape:.2f}%")
    print("-" * 60)
    print("R2 is explained variance relative to the mean; not classification accuracy.")
    print("=" * 60 + "\n")
