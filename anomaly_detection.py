import warnings
import numpy as np
import pandas as pd
import joblib
import os

from sklearn.ensemble import IsolationForest, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")


# Features used purely for anomaly detection (no target, no lag leakage)
ANOMALY_FEATURES = [
    "air_temperature", "occupancy_rate",
    "hour_sin", "hour_cos", "day_sin", "day_cos", "month_sin", "month_cos",
    "is_working_hour", "is_weekend",
    "rolling_mean_24", "rolling_std_24",
    "temp_x_occupancy", "sqft_x_occupancy", "building_age",
]

# Features used for the ML scoring model
MODEL_FEATURES = ANOMALY_FEATURES + [
    "lag_1", "lag_24", "lag_168",
    "square_feet", "meter",
]

# CO2 emission factors (kg per kWh) per meter type
EMISSION_FACTORS = {0: 0.45, 1: 0.20, 2: 0.18, 3: 0.22}

# Recommendation action labels
ACTION_INSPECT  = "Inspect system immediately"
ACTION_HVAC     = "Reduce HVAC — space underoccupied"
ACTION_OFFHOURS = "Shut down equipment after hours"
ACTION_SCHEDULE = "Optimise load schedule"
ACTION_MONITOR  = "Monitor — within normal range"
ACTION_OK       = "No action needed"


# =============================================================================
# SECTION 1 — ANOMALY DETECTION
# =============================================================================

def _select_anomaly_features(df: pd.DataFrame):
    available = [f for f in ANOMALY_FEATURES if f in df.columns]
    X = df[available].copy()

    for col in X.columns:
        X[col] = X[col].fillna(X[col].median())

    return X.values, available


def fit_anomaly_detector(
    df: pd.DataFrame,
    contamination=0.05,
    n_estimators=100,
    random_state=42,
) -> IsolationForest:

    X, _ = _select_anomaly_features(df)

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )

    model.fit(X)
    return model


def detect_anomalies(df, model=None):

    df = df.copy()

    if model is None:
        model_path = "anomaly_model.pkl"

        if not os.path.exists(model_path):
            raise FileNotFoundError("❌ anomaly_model.pkl not found")

        model = joblib.load(model_path)

    X, _ = _select_anomaly_features(df)

    raw_scores = model.decision_function(X)

    # normalize score
    score_min = raw_scores.min()
    score_max = raw_scores.max()

    df["anomaly_score"] = 1 - (raw_scores - score_min) / (score_max - score_min + 1e-9)
    df["anomaly_score"] = df["anomaly_score"].clip(0, 1).round(4)

    # 🔥 FIX: percentile-based anomaly detection (instead of strict -1)
    threshold = np.percentile(raw_scores, 10)
    df["anomaly_flag"] = (raw_scores <= threshold).astype(int)

    return df


# =============================================================================
# SECTION 2 — HYBRID RECOMMENDATION SYSTEM
# =============================================================================

def _encode_primary_use(df: pd.DataFrame):
    df = df.copy()
    le = None

    if "primary_use" in df.columns:
        le = LabelEncoder()
        df["primary_use_enc"] = le.fit_transform(df["primary_use"].astype(str))

    return df, le


def _apply_encoding(df: pd.DataFrame, le: LabelEncoder):
    df = df.copy()

    if le is not None and "primary_use" in df.columns:
        known = set(le.classes_)

        df["primary_use"] = df["primary_use"].apply(
            lambda v: v if v in known else le.classes_[0]
        )

        df["primary_use_enc"] = le.transform(df["primary_use"].astype(str))

    return df


def fit_scoring_model(
    df: pd.DataFrame,
    target_col="meter_reading",
    test_size=0.20,
    random_state=42,
):

    df_enc, le = _encode_primary_use(df)

    feats = [f for f in MODEL_FEATURES if f in df_enc.columns]

    X = df_enc[feats].fillna(0)
    y = df_enc[target_col]

    split = int(len(X) * (1 - test_size))

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=random_state,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred) if len(X_test) > 0 else None

    return model, le, {"mae": mae, "features": feats}


def recommend_actions(df, scoring_model=None, label_encoder=None):

    df = df.copy()

    if "anomaly_flag" not in df.columns:
        df = detect_anomalies(df)

    if scoring_model is None:
        df_enc, le = _encode_primary_use(df)
        scoring_model, le, _ = fit_scoring_model(df_enc)
        label_encoder = le
    else:
        df_enc = _apply_encoding(df, label_encoder)

    feats = [f for f in MODEL_FEATURES if f in df_enc.columns]

    X = df_enc[feats].fillna(0)

    df["predicted_consumption"] = np.maximum(scoring_model.predict(X), 0)
    df["waste"] = df["meter_reading"] - df["predicted_consumption"]

    waste_p50 = df["waste"].quantile(0.50)
    waste_p75 = df["waste"].quantile(0.75)

    df["ml_score"] = df["waste"].apply(lambda w:
        0.4 * (w / (waste_p50 + 1e-9)) if w <= waste_p50 else
        0.7
    )

    df["recommendation_score"] = df["ml_score"]

    return df


# =============================================================================
# SECTION 3 — PERSISTENCE
# =============================================================================

def save_models(anomaly_model, scoring_model, label_encoder):
    joblib.dump(anomaly_model, "anomaly_model.pkl")
    joblib.dump(scoring_model, "scoring_model.pkl")
    if label_encoder:
        joblib.dump(label_encoder, "label_encoder.pkl")


def load_models():
    anomaly_model = joblib.load("anomaly_model.pkl")
    scoring_model = joblib.load("scoring_model.pkl")
    le = joblib.load("label_encoder.pkl") if os.path.exists("label_encoder.pkl") else None

    return anomaly_model, scoring_model, le