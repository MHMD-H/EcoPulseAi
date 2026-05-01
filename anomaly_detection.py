
import warnings
import numpy as np
import pandas as pd
import joblib
import os

from sklearn.ensemble        import IsolationForest, GradientBoostingRegressor
from sklearn.preprocessing   import LabelEncoder
from sklearn.inspection      import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics         import mean_absolute_error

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

#Selects and validates anomaly detection features.
def _select_anomaly_features(df: pd.DataFrame) -> np.ndarray:
    
    available = [f for f in ANOMALY_FEATURES if f in df.columns] #return exsisted columns
    X = df[available].copy()
    for col in X.columns:
        X[col] = X[col].fillna(X[col].median()) #replace with median
    return X.values, available


def fit_anomaly_detector(
    df: pd.DataFrame,
    contamination = 0.05,
    n_estimators = 100,
    random_state = 42,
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

    # لو مفيش موديل → حمّله من الملف
    if model is None:
        model_path = "anomaly_model.pkl"

        if not os.path.exists(model_path):
            raise FileNotFoundError("❌ anomaly_model.pkl not found")

        model = joblib.load(model_path)

    X, _ = _select_anomaly_features(df)

    raw_scores = model.decision_function(X)

    score_range = raw_scores.max() - raw_scores.min() + 1e-9
    df["anomaly_score"] = 1.0 - (raw_scores - raw_scores.min()) / score_range
    df["anomaly_score"] = df["anomaly_score"].round(4)

    df["anomaly_flag"] = (model.predict(X) == -1).astype(int)

    return df


# =============================================================================
# SECTION 2 — HYBRID RECOMMENDATION SYSTEM
# =============================================================================
#Label-encodes the primary_use column if present.
def _encode_primary_use(df: pd.DataFrame) -> tuple:
    
    df = df.copy()
    le = None
    if "primary_use" in df.columns:
        le = LabelEncoder()
        df["primary_use_enc"] = le.fit_transform(df["primary_use"].astype(str))
    return df, le

#Applies a pre-fitted LabelEncoder to a new DataFrame
def _apply_encoding(df: pd.DataFrame, le: LabelEncoder) -> pd.DataFrame:
    
    df = df.copy()
    if le is not None and "primary_use" in df.columns:
        known = set(le.classes_) #each value the model have ever seen

        #replacing new value with
        df["primary_use"] = df["primary_use"].apply(
            lambda v: v if v in known else le.classes_[0]
        )
        df["primary_use_enc"] = le.transform(df["primary_use"].astype(str))
    return df


def fit_scoring_model(
    df: pd.DataFrame,
    target_col= "meter_reading",
    test_size = 0.20,
    random_state = 42,
) -> tuple:
    
    df_enc, le = _encode_primary_use(df)

    extra_feats = ["primary_use_enc"] 
    feats = [f for f in MODEL_FEATURES + extra_feats if f in df_enc.columns]

    X = df_enc[feats].fillna(0)
    y = df_enc[target_col]

    # Temporal split — preserve time order to avoid leakage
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
    y_pred_grad = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred_grad) if len(X_test) > 0 else None
    eval_info = {"mae": round(mae, 4) , "features": feats}

    return model, le, eval_info


def _rule_based_score(row: pd.Series) -> tuple:
    
    anomaly    = row.get("anomaly_flag",    0)
    waste      = row.get("waste",           0.0)
    occupancy  = row.get("occupancy_rate",  0.5)
    temp       = row.get("air_temperature", 20.0)
    is_working = row.get("is_working_hour", 1)
    waste_p75  = row.get("_waste_p75",      0.0)
    waste_p50  = row.get("_waste_p50",      0.0)
    temp_p75   = row.get("_temp_p75",       25.0)

    # --- Layer A: safety rules (highest priority) ---
    if anomaly == 1 and waste > waste_p75:
        return 1.00, ACTION_INSPECT

    if anomaly == 1:
        return 0.85, ACTION_INSPECT

    if waste <= 0:
        return 0.00, ACTION_OK

    # --- Layer B: context-aware rules ---
    if temp > temp_p75 and occupancy < 0.25 and waste > waste_p50:
        return 0.75, ACTION_HVAC

    if not is_working and waste > waste_p50:
        return 0.65, ACTION_OFFHOURS

    if is_working and waste > waste_p75:
        return 0.55, ACTION_SCHEDULE

    return 0.20, ACTION_MONITOR


def _ml_based_score(waste: float, waste_p50: float, waste_p75: float) -> float:
    
    if waste <= 0:
        return 0.0
    if waste <= waste_p50:
        return 0.4 * (waste / (waste_p50 + 1e-9))
    if waste <= waste_p75:
        return 0.4 + 0.3 * ((waste - waste_p50) / (waste_p75 - waste_p50 + 1e-9))
    max_waste = waste_p75 * 3
    return min(0.7 + 0.3 * ((waste - waste_p75) / (max_waste - waste_p75 + 1e-9)), 1.0)


def recommend_actions(
    df: pd.DataFrame,
    scoring_model=None,
    label_encoder=None,
    target_col: str = "meter_reading",
    rule_weight: float = 0.55,
    ml_weight: float = 0.45,
) -> pd.DataFrame:
   
    df = df.copy()

    # --- Ensure anomaly columns exist ---
    if "anomaly_flag" not in df.columns:
        df = detect_anomalies(df)

    # --- Fit or apply encoding ---
    if scoring_model is None or label_encoder is None:
        df_enc, le = _encode_primary_use(df)
        scoring_model, le, _ = fit_scoring_model(df_enc, target_col=target_col)
        label_encoder = le
    else:
        df_enc = _apply_encoding(df, label_encoder)

    # --- Predict expected consumption ---
    extra_feats = ["primary_use_enc"] if "primary_use_enc" in df_enc.columns else []
    feats = [f for f in MODEL_FEATURES + extra_feats if f in df_enc.columns]
    X = df_enc[feats].fillna(0)

    df["predicted_consumption"] = np.maximum(scoring_model.predict(X), 0.0)
    df["waste"] = df[target_col] - df["predicted_consumption"]

    # --- Compute global waste/temp thresholds (on this batch) ---
    waste_p50 = float(df["waste"].quantile(0.50))
    waste_p75 = float(df["waste"].quantile(0.75))
    temp_p75  = float(df["air_temperature"].quantile(0.75)) if "air_temperature" in df.columns else 25.0

    # Inject thresholds as helper columns for rule function
    df["_waste_p75"] = waste_p75
    df["_waste_p50"] = waste_p50
    df["_temp_p75"]  = temp_p75

    # --- Apply rule layer ---
    rule_results = df.apply(_rule_based_score, axis=1)
    df["rule_score"]        = rule_results.apply(lambda x: x[0])
    df["recommended_action"] = rule_results.apply(lambda x: x[1])

    # --- Apply ML scoring layer ---
    df["ml_score"] = df["waste"].apply(
        lambda w: _ml_based_score(w, waste_p50, waste_p75)
    )

    # --- Combine into final score ---
    df["recommendation_score"] = (
        rule_weight * df["rule_score"] + ml_weight * df["ml_score"]
    ).round(4)

    # --- Drop helper columns ---
    df.drop(columns=["_waste_p75", "_waste_p50", "_temp_p75"], inplace=True)

    # --- Select and sort output ---
    out_cols = [
        "building_id", "timestamp",
        "recommended_action", "recommendation_score",
        "rule_score", "ml_score",
        target_col, "predicted_consumption", "waste",
        "anomaly_flag", "anomaly_score",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    result = (
        df[out_cols]
        .sort_values(["building_id", "recommendation_score"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return result


def get_top_recommendations(
    recommendations: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
   
    return (
        recommendations
        .sort_values("recommendation_score", ascending=False)
        .groupby("building_id")
        .head(top_n)
        .reset_index(drop=True)
    )


# =============================================================================
# SECTION 3 — SHAP EXPLAINABILITY
# =============================================================================

def explain_with_shap(
    model,
    X_sample: pd.DataFrame,
    feature_names: list = None,
    n_repeats: int = 15,
    random_state: int = 42,
) -> tuple:
    
    if feature_names is None:
        feature_names = list(X_sample.columns)

    X_np = X_sample.fillna(0).values

    # --- Global importance via permutation ---
    X_filled = X_sample.fillna(0)
    perm = permutation_importance(
        model,
        X_filled,
        model.predict(X_filled),
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    feature_importance_df = pd.DataFrame({
        "feature":         feature_names,
        "importance_mean": perm.importances_mean.round(6),
        "importance_std":  perm.importances_std.round(6),
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    feature_importance_df["rank"] = feature_importance_df.index + 1
    feature_importance_df["pct_of_total"] = (
        feature_importance_df["importance_mean"]
        / (feature_importance_df["importance_mean"].sum() + 1e-9)
        * 100
    ).round(2)

    # --- Local (per-sample) importance approximation ---
    # For each sample: shap_approx[i, j] = global_importance[j] × deviation[i, j]
    # deviation = (x_ij - mean_j) / (std_j + ε)
    col_means = X_np.mean(axis=0)
    col_stds  = X_np.std(axis=0) + 1e-9
    deviations = (X_np - col_means) / col_stds              # (n_samples, n_features)

    # Re-order global importances to match original feature order
    importance_map = dict(zip(
        feature_importance_df["feature"],
        feature_importance_df["importance_mean"]
    ))
    global_imp = np.array([importance_map.get(f, 0.0) for f in feature_names])

    shap_values = deviations * global_imp                    # (n_samples, n_features)

    return shap_values, feature_importance_df


def get_sample_explanation(
    shap_values: np.ndarray,
    feature_names: list,
    sample_index: int = 0,
    top_n: int = 10,
) -> pd.DataFrame:
   
    vals = shap_values[sample_index]
    explanation = pd.DataFrame({
        "feature":    feature_names,
        "shap_value": vals.round(6),
    }).reindex(pd.Series(np.abs(vals)).sort_values(ascending=False).index)

    explanation["direction"] = explanation["shap_value"].apply(
        lambda v: "↑ increases consumption" if v > 0
        else "↓ decreases consumption" if v < 0
        else "— no effect"
    )
    return explanation.head(top_n).reset_index(drop=True)


def summarise_explanations(
    shap_values: np.ndarray,
    feature_names: list,
    df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    
    mean_abs   = np.abs(shap_values).mean(axis=0)
    mean_shap  = shap_values.mean(axis=0)

    summary = pd.DataFrame({
        "feature":          feature_names,
        "mean_abs_shap":    mean_abs.round(6),
        "mean_shap":        mean_shap.round(6),
        "direction":        ["↑" if v > 0 else "↓" for v in mean_shap],
    }).sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)

    summary["rank"] = summary.index + 1
    return summary


# =============================================================================
# SECTION 4 — PERSISTENCE HELPERS
# =============================================================================

def save_models(
    anomaly_model: IsolationForest,
    scoring_model,
    label_encoder,
    output_dir: str = ".",
) -> None:

    import os
    joblib.dump(anomaly_model, os.path.join(output_dir, "anomaly_model.pkl"))
    joblib.dump(scoring_model, os.path.join(output_dir, "scoring_model.pkl"))
    if label_encoder is not None:
        joblib.dump(label_encoder, os.path.join(output_dir, "label_encoder.pkl"))


def load_models(output_dir: str = ".") -> tuple:
   
    import os
    anomaly_model = joblib.load(os.path.join(output_dir, "anomaly_model.pkl"))
    scoring_model = joblib.load(os.path.join(output_dir, "scoring_model.pkl"))
    le_path = os.path.join(output_dir, "label_encoder.pkl")
    label_encoder = joblib.load(le_path) if os.path.exists(le_path) else None
    return anomaly_model, scoring_model, label_encoder