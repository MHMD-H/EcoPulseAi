import pandas as pd
import os

# ==========================
# PATH (حل مشكلة الملفات نهائيًا)
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "DataDetox100%.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "sample_input.csv")

# ==========================
# LOAD DATA
# ==========================
df = pd.read_csv(DATA_PATH)

# ==========================
# FILTER (مبنى واحد)
# ==========================
df = df[df["building_id"] == 32]

# ==========================
# SORT BY TIME
# ==========================
df = df.sort_values("timestamp")

# ==========================
# TAKE SAMPLE (250 ROWS)
# ==========================
sample = df.iloc[:250]

# ==========================
# REQUIRED COLUMNS ONLY
# ==========================
cols = [
    "timestamp",
    "meter","site_id","primary_use","square_feet",
    "air_temperature","cloud_coverage","dew_temperature",
    "precip_depth_1_hr","sea_level_pressure",
    "wind_direction","wind_speed","building_age",
    "hour","day_of_week","month",
    "is_weekend","is_working_hour","occupancy_rate",
    "meter_reading"
]

sample = sample[cols]

# ==========================
# SAVE FILE
# ==========================
sample.to_csv(OUTPUT_PATH, index=False)

print("✅ sample_input.csv اتعمل بنجاح")
print("📁 Path:", OUTPUT_PATH)
df.to_json("sample_real.json", orient="records")
