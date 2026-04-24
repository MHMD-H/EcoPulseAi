from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

app = FastAPI()

# السماح للـ frontend يتصل
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Load Data
# -------------------------
df = pd.read_csv("data.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["co2_emissions"] = df["energy_kwh"] * 0.233


# -------------------------
# API 1: CO2 per building
# -------------------------
@app.get("/co2/buildings")
def co2_buildings():
    result = (
        df.groupby("building_id")["co2_emissions"]
        .sum()
        .reset_index()
        .rename(columns={"co2_emissions": "total_co2"})
    )
    return result.to_dict(orient="records")


# -------------------------
# API 2: CO2 intensity
# -------------------------
@app.get("/co2/intensity")
def co2_intensity():
    total_co2 = df["co2_emissions"].sum()
    total_energy = df["energy_kwh"].sum()

    return {
        "total_co2": float(total_co2),
        "total_energy": float(total_energy),
        "intensity": float(total_co2 / total_energy)
    }


# -------------------------
# API 3: Trend
# -------------------------
@app.get("/co2/trend")
def co2_trend():
    trend = (
        df.set_index("timestamp")
        .resample("M")["co2_emissions"]
        .sum()
        .reset_index()
    )

    trend["timestamp"] = trend["timestamp"].astype(str)
    return trend.to_dict(orient="records")