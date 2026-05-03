from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict
import pandas as pd
import numpy as np

from predict import predict
from anomaly_detection import detect_anomalies
from carbon_engine import carbon_pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_COLS = [
    "timestamp",
    "building_id",
    "meter_reading",
    "prediction",
    "anomaly_flag",
    "anomaly_score",
    "CO2",
    "waste",
]


def _safe_defaults(df: pd.DataFrame) -> pd.DataFrame:
    defaults = {
        "meter_reading": 0.0,
        "prediction": 0.0,
        "anomaly_flag": 0,
        "anomaly_score": 0.0,
        "CO2": 0.0,
        "waste": 0.0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    return df


@app.post("/run")
def run_pipeline(data: List[Dict]):
    try:

        df = pd.DataFrame(data)

        if df.empty:
            return []

        if "building_id" not in df.columns:
            df["building_id"] = "UNKNOWN"

        df["building_id"] = df["building_id"].astype(str)

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        # ==========================
        # PREDICTION
        # ==========================
        try:
            pred_df = predict(df.copy())

            # 🔥 FIX: ensure building_id exists
            if "building_id" not in pred_df.columns:
                pred_df["building_id"] = df["building_id"].values

            pred_df["building_id"] = pred_df["building_id"].astype(str)
            pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"], utc=True, errors="coerce")

            df = df.merge(
                pred_df[["timestamp", "building_id", "prediction"]],
                on=["timestamp", "building_id"],
                how="left",
            )

        except Exception as e:
            print(f"❌ Predict error: {e}")
            df["prediction"] = np.nan

        df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce").fillna(0.0)

        # ==========================
        # ANOMALY
        # ==========================
        try:
            anom_df = detect_anomalies(df.copy())

            # 🔥 FIX: ensure building_id exists
            if "building_id" not in anom_df.columns:
                anom_df["building_id"] = df["building_id"].values

            anom_df["building_id"] = anom_df["building_id"].astype(str)
            anom_df["timestamp"] = pd.to_datetime(anom_df["timestamp"], utc=True, errors="coerce")

            df = df.merge(
                anom_df[["timestamp", "building_id", "anomaly_flag", "anomaly_score"]],
                on=["timestamp", "building_id"],
                how="left",
            )

        except Exception as e:
            print(f"❌ Anomaly error: {e}")
            df["anomaly_flag"] = 0
            df["anomaly_score"] = 0.0

        df["anomaly_flag"] = pd.to_numeric(df["anomaly_flag"], errors="coerce").fillna(0).astype(int)
        df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0.0)

        if df["anomaly_score"].max() <= 1.0:
            df["anomaly_score"] = (df["anomaly_score"] * 100).round(2)

        # ==========================
        # CARBON
        # ==========================
        try:
            df_carbon, _, _ = carbon_pipeline(df.copy())

            df["CO2"] = df_carbon["CO2"].reset_index(drop=True)

        except Exception as e:
            print(f"❌ Carbon error: {e}")
            df["CO2"] = (df["prediction"] * 0.4).round(4)

        df["CO2"] = pd.to_numeric(df["CO2"], errors="coerce").fillna(0.0)

        # ==========================
        # WASTE
        # ==========================
        df["meter_reading"] = pd.to_numeric(df.get("meter_reading", 0), errors="coerce").fillna(0.0)
        df["waste"] = (df["meter_reading"] - df["prediction"]).round(4)

        # ==========================
        # FINAL CLEANUP
        # ==========================
        df = _safe_defaults(df)
        df = df.fillna(0)

        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        return df[OUTPUT_COLS].to_dict(orient="records")

    except Exception as e:
        print(f"🔥 CRITICAL ERROR: {e}")
        return {"error": str(e)}