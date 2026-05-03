import pandas as pd
import joblib
import os

from anomaly_detection import fit_anomaly_detector

# ==========================
# PATH FIX
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "sample_input.csv")

# ==========================
# Load Data
# ==========================
df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# ==========================
# Train Model
# ==========================
model = fit_anomaly_detector(df)

joblib.dump(model, os.path.join(BASE_DIR, "anomaly_model.pkl"))

print("✅ anomaly_model.pkl created successfully")