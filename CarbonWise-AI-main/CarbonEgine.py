import pandas as pd

# -----------------------------------
# 1. LOAD DATA
# -----------------------------------
def load_data(path):
    df = pd.read_csv(path)
    return df


# -----------------------------------
# 2. PREPARE DATA
# -----------------------------------
def prepare_data(df):
    df = df.copy()

    # rename علشان يكون واضح
    df["energy_kwh"] = df["meter_reading"]

    # تحويل الوقت
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


# -----------------------------------
# 3. CALCULATE CO2
# -----------------------------------
def calculate_emissions(df, emission_factor=0.4):
    df = df.copy()
 
    df["co2_emissions"] = df["energy_kwh"] * emission_factor

    return df


# -----------------------------------
# 4. CO2 PER BUILDING
# -----------------------------------
def co2_per_building(df):
    result = (
        df.groupby("building_id")["co2_emissions"]
        .sum()
        .reset_index()
        .rename(columns={"co2_emissions": "total_co2"})
        .sort_values("total_co2", ascending=False)
    )
    return result


# -----------------------------------
# 5. CO2 INTENSITY (احترافي)
# -----------------------------------
def co2_intensity(df):
    df = df.copy()

    df["co2_per_sqft"] = df["co2_emissions"] / df["square_feet"]
    df["co2_per_person"] = df["co2_emissions"] / (df["occupancy_rate"] + 1)

    return df[[
        "building_id",
        "co2_per_sqft",
        "co2_per_person"
    ]]


# -----------------------------------
# 6. CARBON TREND
# -----------------------------------
def co2_trend(df, freq="D"):
    trend = (
        df.set_index("timestamp")
        .resample(freq)["co2_emissions"]
        .sum()
        .reset_index()
    )
    return trend


# -----------------------------------
# 7. CARBON RANKING
# -----------------------------------
def carbon_ranking(df):
    ranking = (
        df.groupby("building_id")["co2_emissions"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    ranking["rank"] = ranking["co2_emissions"].rank(ascending=False)

    return ranking


# -----------------------------------
# 8. CARBON ALERTS
# -----------------------------------
def carbon_alerts(df):
    alerts = []

    if df["co2_emissions"].max() > df["co2_emissions"].mean() * 2:
        alerts.append({
            "type": "high_co2_spike",
            "message": "🚨 High CO2 spike detected"
        })

    if df["co2_emissions"].mean() > 500:
        alerts.append({
            "type": "high_average_co2",
            "message": "⚠️ High average CO2 emissions"
        })

    return alerts


# -----------------------------------
# 9. KPI CALCULATIONS
# -----------------------------------
def calculate_kpis(df):
    return {
        "total_co2": float(df["co2_emissions"].sum()),
        "avg_co2": float(df["co2_emissions"].mean()),
        "max_co2": float(df["co2_emissions"].max())
    }


# -----------------------------------
# 10. MAIN ENGINE FUNCTION
# -----------------------------------
def run_carbon_engine(file_path):

    # Load
    df = load_data(file_path)

    # Prepare
    df = prepare_data(df)

    # Calculate CO2
    df = calculate_emissions(df)

    # Analytics
    building = co2_per_building(df)
    intensity = co2_intensity(df)
    trend = co2_trend(df)
    ranking = carbon_ranking(df)
    alerts = carbon_alerts(df)
    kpis = calculate_kpis(df)

    # -----------------------------------
    # OUTPUT (API READY)
    # -----------------------------------
    return {
        "kpis": kpis,

        "co2_trend": trend.to_dict(orient="records"),

        "co2_per_building": building.to_dict(orient="records"),

        "co2_intensity": intensity.to_dict(orient="records"),

        "ranking": ranking.to_dict(orient="records"),

        "-alerts": alerts
    }


# -----------------------------------
# 11. MAIN (للتجربة)
# -----------------------------------
if __name__ == "_main_":
    file_path = "your_data.csv"

    result = run_carbon_engine(file_path)

    print(result["kpis"])
    print("Done ✅")