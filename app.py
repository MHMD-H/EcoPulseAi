from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict
import pandas as pd
import numpy as np

from predict import predict
from anomaly_detection import detect_anomalies
from carbon_engine import carbon_pipeline

app = FastAPI()

# ── CORS: allow the dashboard (any origin in dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Output columns we guarantee are always present
OUTPUT_COLS = [
    "timestamp",
    "building_id",
    "prediction",
    "anomaly_flag",
    "anomaly_score",
    "CO2",
    "waste",
]


def _safe_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure every output column exists with a safe fallback value."""
    defaults = {
        "prediction":    0.0,
        "anomaly_flag":  0,
        "anomaly_score": 0.0,
        "CO2":           0.0,
        "waste":         0.0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    return df


@app.post("/run")
def run_pipeline(data: List[Dict]):
    try:
        # ── 1. Build DataFrame ──────────────────────────────────────────
        df = pd.DataFrame(data)

        if df.empty:
            return []

        # Ensure building_id is always a string so merges align
        if "building_id" not in df.columns:
            df["building_id"] = "UNKNOWN"
        df["building_id"] = df["building_id"].astype(str)

        # Parse timestamp once, keep original string for output
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        # ── 2. Prediction ───────────────────────────────────────────────
        try:
            pred_df = predict(df.copy())
            # predict() returns [building_id?, timestamp, prediction]
            # Merge on both keys when building_id is present in result
            merge_keys = ["timestamp"]
            if "building_id" in pred_df.columns:
                merge_keys = ["timestamp", "building_id"]

            df = df.merge(pred_df[merge_keys + ["prediction"]],
                          on=merge_keys, how="left")

        except Exception as e:
            print(f"❌ Predict error: {e}")
            df["prediction"] = 0.0

        df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce").fillna(0.0)

        # ── 3. Anomaly Detection ────────────────────────────────────────
        try:
            anom_df = detect_anomalies(df.copy())
            anom_cols = ["timestamp", "anomaly_flag", "anomaly_score"]

            # Include building_id in merge key if available
            if "building_id" in anom_df.columns:
                anom_cols = ["timestamp", "building_id", "anomaly_flag", "anomaly_score"]
                merge_keys_anom = ["timestamp", "building_id"]
            else:
                merge_keys_anom = ["timestamp"]

            df = df.merge(anom_df[anom_cols], on=merge_keys_anom, how="left")

        except Exception as e:
            print(f"❌ Anomaly error: {e}")
            df["anomaly_flag"]  = 0
            df["anomaly_score"] = 0.0

        df["anomaly_flag"]  = pd.to_numeric(df["anomaly_flag"],  errors="coerce").fillna(0).astype(int)
        df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0.0)

        # Normalise score: if it looks like 0-1 range, scale to 0-100
        if df["anomaly_score"].max() <= 1.0:
            df["anomaly_score"] = (df["anomaly_score"] * 100).round(2)

        # ── 4. Carbon Pipeline ──────────────────────────────────────────
        try:
            df_carbon, _, _ = carbon_pipeline(df.copy())
            if "CO2" in df_carbon.columns:
                df["CO2"] = df_carbon["CO2"].values
            else:
                raise ValueError("CO2 column missing from carbon_pipeline output")

        except Exception as e:
            print(f"❌ Carbon error: {e}")
            # Fallback: estimate CO2 from prediction using electricity factor
            df["CO2"] = (df["prediction"] * 0.4).round(4)

        df["CO2"] = pd.to_numeric(df["CO2"], errors="coerce").fillna(0.0)

        # ── 5. Waste = actual meter reading − AI prediction ─────────────
        if "meter_reading" in df.columns:
            df["meter_reading"] = pd.to_numeric(df["meter_reading"], errors="coerce").fillna(0.0)
            df["waste"] = (df["meter_reading"] - df["prediction"]).round(4)
        else:
            df["waste"] = 0.0

        # ── 6. Final cleanup ────────────────────────────────────────────
        df = _safe_defaults(df)
        df = df.fillna(0)

        # Serialise timestamp back to ISO string
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        return df[OUTPUT_COLS].to_dict(orient="records")

    except Exception as e:
        print(f"🔥 CRITICAL ERROR: {e}")
        return {"error": str(e)}