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
# FIX: added meter_reading so the frontend can derive actual = meter_reading
OUTPUT_COLS = [
    "timestamp",
    "building_id",
    "meter_reading",   # ← NEW: frontend needs this for actual line
    "prediction",
    "anomaly_flag",
    "anomaly_score",
    "CO2",
    "waste",
]


def _safe_defaults(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure every output column exists with a safe fallback value."""
    defaults = {
        "meter_reading": 0.0,   # ← NEW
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
            # predict() always returns [building_id, timestamp, prediction]
            # FIX: always merge on BOTH keys — single-key merge caused row
            #      misalignment when multiple buildings share a timestamp
            pred_df["building_id"] = pred_df["building_id"].astype(str)
            pred_df["timestamp"]   = pd.to_datetime(pred_df["timestamp"], utc=True, errors="coerce")
            df = df.merge(
                pred_df[["timestamp", "building_id", "prediction"]],
                on=["timestamp", "building_id"],
                how="left",
            )
        except Exception as e:
            # FIX: log the real error; do NOT silently zero — keeps debugging possible
            print(f"❌ Predict error: {e}")
            df["prediction"] = np.nan   # NaN → visible in logs, filled later

        # Coerce; NaN → 0 only as last resort
        df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce").fillna(0.0)

        # ── 3. Anomaly Detection ────────────────────────────────────────
        try:
            anom_df = detect_anomalies(df.copy())
            # FIX: always merge on both keys (same reason as prediction above)
            anom_df["building_id"] = anom_df["building_id"].astype(str)
            anom_df["timestamp"]   = pd.to_datetime(anom_df["timestamp"], utc=True, errors="coerce")
            df = df.merge(
                anom_df[["timestamp", "building_id", "anomaly_flag", "anomaly_score"]],
                on=["timestamp", "building_id"],
                how="left",
            )
        except Exception as e:
            print(f"❌ Anomaly error: {e}")
            df["anomaly_flag"]  = 0
            df["anomaly_score"] = 0.0

        df["anomaly_flag"]  = pd.to_numeric(df["anomaly_flag"],  errors="coerce").fillna(0).astype(int)
        df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0.0)

        # FIX: normalise score to 0-100 only if ALL values are <= 1
        # (avoid double-scaling if detect_anomalies already returns 0-100)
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