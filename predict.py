import pandas as pd
import joblib

# ==========================
# Load Saved Model
# ==========================
model = joblib.load("best_model.pkl")
columns = joblib.load("model_columns.pkl")

# ==========================
# New Data
# ==========================
data = {
    "building_id": [5],
    "meter": [0],
    "site_id": [1],
    "square_feet": [20000],
    "air_temperature": [30],
    "dew_temperature": [20],
    "cloud_coverage": [2],
    "precip_depth_1_hr": [0],
    "sea_level_pressure": [1012],
    "wind_direction": [180],
    "wind_speed": [5],
    "building_age": [10],
    "hour": [14],
    "day_of_week": [2],
    "month": [7],
    "is_weekend": [0],
    "is_working_hour": [1],
    "occupancy_rate": [1],
    "primary_use": ["Office"]
}

df = pd.DataFrame(data)

# ==========================
# Convert Dummy
# ==========================
df = pd.get_dummies(df, columns=["primary_use"])

# ==========================
# Match Columns
# ==========================
for col in columns:
    if col not in df.columns:
        df[col] = 0

df = df[columns]

# ==========================
# Predict
# ==========================
pred = model.predict(df)

print("="*50)
print("Predicted Meter Reading =", round(pred[0],2))
print("="*50)
