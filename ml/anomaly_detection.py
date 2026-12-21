import os
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# ==========================================
# PATHS
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models", "anomaly_model.pkl"
)


# ==========================================
# Columns to ignore
# ==========================================
ANOMALY_FEATURES = [
    "meter", "log_reading", "reading_per_sqft", "hour",
    "air_temperature", "occupancy_rate", "square_feet",
]


# ==========================================
# Cached model
# ==========================================
_model = None


# ==========================================
# Feature extraction
# ==========================================
def _feature_frame(
    df: pd.DataFrame
) -> pd.DataFrame:

    required = ["timestamp", "meter", "meter_reading", "square_feet",
                "air_temperature", "occupancy_rate"]
    if any(col not in df for col in required):
        raise ValueError("Missing anomaly feature metadata")
    X = df[["meter", "air_temperature", "occupancy_rate", "square_feet"]].copy()
    X["log_reading"] = np.log1p(df["meter_reading"])
    X["reading_per_sqft"] = df["meter_reading"] / df["square_feet"].where(df["square_feet"] > 0)
    X["hour"] = pd.to_datetime(df["timestamp"], utc=True).dt.hour
    if "air_temperature_missing" in df:
        X.loc[df["air_temperature_missing"].eq(1), "air_temperature"] = np.nan
    return X[ANOMALY_FEATURES].astype(np.float32)


# ==========================================
# Train anomaly detector
# ==========================================
def fit_anomaly_detector(
    df: pd.DataFrame
) -> Pipeline:

    X = _feature_frame(df)

    model = Pipeline(
        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "model",

                IsolationForest(

                    # Faster
                    n_estimators=50,

                    # Huge speed boost
                    max_samples=min(50000, len(X)),

                    # Better realistic anomaly %
                    contamination=0.02,

                    random_state=42,

                    # Parallel
                    n_jobs=6,
                )
            ),
        ]
    )

    model.fit(X)

    return model


# ==========================================
# Load model
# ==========================================
def load_model():
    global _model
    if _model is not None:
        return _model
    path = Path(MODEL_PATH)
    manifest = json.loads(path.with_name("anomaly_selection.json").read_text(encoding="utf8"))
    if manifest["artifact"] != path.name:
        raise ValueError("Anomaly artifact does not match selection manifest")
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["artifact_sha256"]:
        raise ValueError("Anomaly artifact hash does not match selection manifest")
    estimator = joblib.load(path)
    if list(estimator.feature_names_in_) != ANOMALY_FEATURES or manifest["features"] != ANOMALY_FEATURES:
        raise ValueError("Anomaly feature schema does not match")
    _model = estimator
    return _model


# ==========================================
# Normalize anomaly score
# ==========================================
def _normalize_scores(
    df: pd.DataFrame,
    raw_scores: np.ndarray
) -> pd.DataFrame:
    # IsolationForest decision zero is the fixed normal/anomalous boundary.
    df["anomaly_score"] = np.clip(0.5 - raw_scores, 0, 1)
    return df


# ==========================================
# Detect anomalies
# ==========================================
def detect_anomalies(
    df: pd.DataFrame
) -> pd.DataFrame:

    df = df.copy()

    model = load_model()

    X = _feature_frame(df)

    # Faster scoring
    raw_scores = (
        model.decision_function(X)
    )

    # Normalize
    df = _normalize_scores(
        df,
        raw_scores
    )

    # Flags
    df["anomaly_flag"] = (
        raw_scores < 0
    ).astype(np.int8)

    # Severity
    df["severity"] = np.select(

        [
            df["anomaly_score"] >= 0.75,
            df["anomaly_score"] >= 0.65,
            raw_scores < 0,
        ],

        [
            "Critical",
            "High",
            "Medium",
        ],

        default="Normal",
    )

    # Explanations
    df["anomaly_explanation"] = np.select(

        [
            df["severity"].eq("Critical"),
            df["severity"].eq("High"),
            df["severity"].eq("Medium"),
        ],

        [
            (
                "Severe abnormal energy "
                "behavior detected."
            ),

            (
                "Unusual energy behavior detected."
            ),

            (
                "Moderate deviation "
                "from normal usage pattern."
            ),
        ],

        default="No abnormal behavior detected."
    )

    return df


# ==========================================
# Smart recommendations
# ==========================================
def recommend_actions(
    df: pd.DataFrame
) -> pd.DataFrame:

    df = df.copy()

    df["recommendation"] = np.select(

        [
            df["severity"].eq("Critical"),

            df["severity"].eq("High"),

            df["severity"].eq("Medium"),
        ],

        [

            (
                "Immediate inspection required. "
                "Possible HVAC malfunction, "
                "meter anomaly, or abnormal "
                "occupancy spike detected."
            ),

            (
                "Review HVAC schedules, "
                "lighting runtime, occupancy "
                "patterns, and recent "
                "equipment activity."
            ),

            (
                "Monitor energy usage for "
                "recurring irregularities "
                "during upcoming intervals."
            ),
        ],

        default=(
            "System operating within "
            "normal parameters."
        )
    )

    df["recommendation_score"] = (
        pd.to_numeric(
            df["anomaly_score"],
            errors="coerce"
        )
        .fillna(0)
        .astype(np.float32)
    )

    return df