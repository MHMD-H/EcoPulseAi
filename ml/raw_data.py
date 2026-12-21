import os
import numpy as np
import pandas as pd

# ============================================================
# المسارات
# ============================================================
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH    = os.path.join(BASE_DIR, 'data', 'raw', 'train.csv')
WEATHER_PATH  = os.path.join(BASE_DIR, 'data', 'raw', 'weather_train.csv')
BUILDING_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'building_metadata.csv')
CLEAN_PATH    = os.path.join(BASE_DIR, 'data', 'processed', 'clean_data_final.csv')
PLOTS_DIR     = os.path.join(BASE_DIR, 'reports')


# ============================================================
# 1. تحميل البيانات
# ============================================================
def load_data(train_path, weather_path, building_path, n_buildings=150, seed=42):
    df_t = pd.read_csv(train_path)
    df_m = pd.read_csv(building_path)
    df_w = pd.read_csv(weather_path)

    building_counts = df_t.groupby('building_id')['meter_reading'].count().reset_index()
    building_counts.columns = ['building_id', 'row_count']
    complete_buildings = building_counts[building_counts['row_count'] >= 8000]

    np.random.seed(seed)
    selected_ids = complete_buildings['building_id'].sample(n_buildings).values
    df_t = df_t[df_t['building_id'].isin(selected_ids)]

    df = df_t.merge(df_m, on='building_id', how='left')
    df = df.merge(df_w, on=['site_id', 'timestamp'], how='left')

    print(f"تم تحميل الداتا: {df.shape[0]:,} row x {df.shape[1]} عمود")
    print(f"عدد المباني: {df['building_id'].nunique()}")
    return df


# ============================================================
# 2. استكشاف البيانات
# ============================================================
def explore_data(df):
    print("=" * 60)
    print("Missing Values Report")
    print("=" * 60)
    missing     = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df  = pd.DataFrame({'count': missing, 'percent': missing_pct})
    missing_df  = missing_df[missing_df['count'] > 0].sort_values('percent', ascending=False)
    print(missing_df)
    print(f"اجمالي الاعمدة فيها missing: {len(missing_df)}")
    print(f"اجمالي missing values: {missing.sum():,}")

    print("\n" + "=" * 60)
    print("meter_reading - احصائيات اساسية")
    print("=" * 60)
    print(df['meter_reading'].describe())
    print(f"عدد القيم = 0: {(df['meter_reading'] == 0).sum():,}")
    print(f"نسبتها: {(df['meter_reading'] == 0).mean() * 100:.2f}%")

    print("\n" + "=" * 60)
    print("توزيع انواع العدادات")
    print("=" * 60)
    meter_map = {0: 'electricity', 1: 'chilledwater', 2: 'steam', 3: 'hotwater'}
    print(df['meter'].value_counts().rename(meter_map))

    print("\n" + "=" * 60)
    print("توزيع primary_use")
    print("=" * 60)
    print(df['primary_use'].value_counts())

    print("\n" + "=" * 60)
    print("نطاق الزمن")
    print("=" * 60)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    print(f"من: {df['timestamp'].min()} - الى: {df['timestamp'].max()}")

    print("\n" + "=" * 60)
    print("year_built و floor_count")
    print("=" * 60)
    print(df[['year_built', 'floor_count']].describe())


# ============================================================
# 3. تنظيف البيانات
# ============================================================
def clean_data(df):
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='raise')
    df = df.sort_values(['building_id', 'meter', 'timestamp']).reset_index(drop=True)
    if df.duplicated(['building_id', 'meter', 'timestamp']).any():
        raise ValueError("Duplicate reading identity")
    df.drop(columns=['floor_count'], errors='ignore', inplace=True)
    if 'year_built' in df:
        df['building_age'] = df['timestamp'].dt.year - df['year_built']
        df.drop(columns=['year_built'], inplace=True)

    # Leave missing weather and metadata for the training-fitted imputer.
    # Keep observed zero streaks and spikes intact for anomaly evaluation.
    for col in ['air_temperature', 'dew_temperature', 'sea_level_pressure',
                'wind_speed', 'wind_direction', 'cloud_coverage']:
        df[f'{col}_missing'] = df[col].isna().astype(int)

    df['meter_reading'] = pd.to_numeric(df['meter_reading'], errors='raise')
    if (df['meter_reading'].dropna() < 0).any():
        raise ValueError("Negative meter readings")

    df['meter_reading_log'] = np.log1p(df['meter_reading'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_working_hour'] = ((df['hour'].between(8, 18)) & (df['is_weekend'] == 0)).astype(int)

    factory_types = ['Office', 'Technology/science', 'Warehouse/storage', 'Utility', 'Services']
    df = df[df['primary_use'].isin(factory_types)].copy()
    hour = df['hour']
    df['occupancy_rate'] = np.select(
        [df['is_weekend'].eq(1), hour.lt(7), hour.lt(9), hour.lt(17), hour.lt(19)],
        [0.1, 0.0, 0.4, 1.0, 0.4], default=0.0
    )
    return df


# ============================================================
# 4. رسوم EDA
# ============================================================
def plot_eda(df, plots_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style='whitegrid')
    df_plot = df.copy()  # نسخة مؤقتة عشان متتأثرش الداتا الاصلية

    meter_map = {0: 'Electricity', 1: 'Chilled Water', 2: 'Steam', 3: 'Hot Water'}
    df_plot['meter_name'] = df_plot['meter'].map(meter_map)

    # رسم 1 - توزيع العدادات
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df_plot['meter_name'].value_counts().plot(kind='bar', ax=axes[0], color='steelblue')
    axes[0].set_title('عدد القراءات لكل نوع عداد')
    axes[0].set_xlabel('نوع العداد')
    axes[0].set_ylabel('العدد')
    axes[0].tick_params(axis='x', rotation=45)
    df_plot.groupby('meter_name')['meter_reading'].mean().plot(kind='bar', ax=axes[1], color='coral')
    axes[1].set_title('متوسط الاستهلاك لكل نوع عداد')
    axes[1].set_xlabel('نوع العداد')
    axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
    axes[1].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'eda_01_meter_distribution.png'), dpi=150)
    plt.close()
    print("تم حفظ رسم 1")

    # رسم 2 - الوقت
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df_plot.groupby('hour')['meter_reading'].mean().plot(
        ax=axes[0], color='steelblue', marker='o')
    axes[0].set_title('متوسط الاستهلاك على مدار اليوم')
    axes[0].set_xlabel('الساعة')
    axes[0].set_ylabel('متوسط الاستهلاك (kWh)')
    axes[0].axvspan(8, 18, alpha=0.1, color='green', label='ساعات العمل')
    axes[0].legend()
    day_map = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri', 5:'Sat', 6:'Sun'}
    df_plot['day_name'] = df_plot['day_of_week'].map(day_map)
    df_plot.groupby('day_name')['meter_reading'].mean().reindex(
        ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']).plot(
        kind='bar', ax=axes[1], color='coral')
    axes[1].set_title('متوسط الاستهلاك لكل يوم في الاسبوع')
    axes[1].set_xlabel('اليوم')
    axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
    axes[1].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'eda_02_time_patterns.png'), dpi=150)
    plt.close()
    print("تم حفظ رسم 2")

    # رسم 3 - الطقس
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(df_plot['air_temperature'], df_plot['meter_reading'],
                    alpha=0.01, color='steelblue', s=1)
    axes[0].set_title('علاقة درجة الحرارة بالاستهلاك')
    axes[0].set_xlabel('درجة الحرارة (C)')
    axes[0].set_ylabel('الاستهلاك (kWh)')
    month_map = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun',
                 7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
    df_plot['month_name'] = df_plot['month'].map(month_map)
    df_plot.groupby('month_name')['meter_reading'].mean().reindex(
        list(month_map.values())).plot(kind='bar', ax=axes[1], color='coral')
    axes[1].set_title('متوسط الاستهلاك لكل شهر')
    axes[1].set_xlabel('الشهر')
    axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
    axes[1].tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'eda_03_weather_patterns.png'), dpi=150)
    plt.close()
    print("تم حفظ رسم 3")

    # رسم 4 - نوع المبنى والـ correlation
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    df_plot.groupby('primary_use')['meter_reading'].mean().sort_values().plot(
        kind='barh', ax=axes[0], color='steelblue')
    axes[0].set_title('متوسط الاستهلاك لكل نوع مبنى')
    axes[0].set_xlabel('متوسط الاستهلاك (kWh)')
    numeric_cols = ['meter_reading', 'air_temperature', 'dew_temperature',
                    'wind_speed', 'square_feet', 'building_age',
                    'hour', 'is_working_hour', 'is_weekend', 'occupancy_rate']
    sns.heatmap(df_plot[numeric_cols].corr(), annot=True, fmt='.2f',
                cmap='coolwarm', ax=axes[1], annot_kws={'size': 8})
    axes[1].set_title('Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'eda_04_building_correlation.png'), dpi=150)
    plt.close()
    print("تم حفظ رسم 4")


# ============================================================
# 5. Feature Engineering
# ============================================================
def feature_engineering(df):

    # Hourly history per building and meter; never include the target.
    df = df.sort_values(['building_id', 'meter', 'timestamp']).copy()
    for _, group in df.groupby(['building_id', 'meter']):
        history = group.set_index('timestamp')['meter_reading']
        for lag in [1, 24, 168]:
            values = history.reindex(history.index - pd.Timedelta(hours=lag)).to_numpy()
            df.loc[group.index, f'lag_{lag}'] = values
            df.loc[group.index, f'lag_{lag}_available'] = pd.notna(values).astype(int)
        window = history.rolling('24h', closed='left', min_periods=1)
        df.loc[group.index, 'rolling_mean_24'] = window.mean().to_numpy()
        df.loc[group.index, 'rolling_std_24'] = window.std().to_numpy()

    # --- Cyclical Time Encoding ---
    df['hour_sin']        = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']        = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin']         = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos']         = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin']       = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos']       = np.cos(2 * np.pi * df['month'] / 12)

    # --- Interaction Features ---
    df['temp_x_occupancy']       = df['air_temperature']  * df['occupancy_rate']
    df['sqft_x_occupancy']       = df['square_feet']      * df['occupancy_rate']
    df['age_x_meter']            = df['building_age']     * df['meter']
    df['humidity_x_temperature'] = df['dew_temperature']  * df['air_temperature']

    # Preserve the training convention: unavailable history is encoded as zero.
    lag_cols = ['lag_1', 'lag_24', 'lag_168', 'rolling_mean_24', 'rolling_std_24']
    for col in lag_cols:
        df[col] = df[col].fillna(0)

    return df


def create_features(df):

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_working_hour"] = ((df["hour"].between(8, 18)) & (df["is_weekend"] == 0)).astype(int)

    if "building_id" not in df:
        df["building_id"] = "UNKNOWN"
    if "meter_reading" not in df:
        df["meter_reading"] = np.nan
    for col in ["air_temperature", "dew_temperature", "sea_level_pressure",
                "wind_speed", "wind_direction", "cloud_coverage"]:
        if col in df:
            flag = f"{col}_missing"
            if flag not in df:
                df[flag] = df[col].isna().astype(int)
            df.loc[df[flag].eq(1), col] = np.nan

    required = ["meter", "air_temperature", "dew_temperature", "square_feet",
                "building_age", "occupancy_rate"]
    if any(col not in df for col in required):
        raise ValueError("Missing required feature metadata")

    return feature_engineering(df)

# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    df = load_data(TRAIN_PATH, WEATHER_PATH, BUILDING_PATH)
    explore_data(df)
    df = clean_data(df)
    df = feature_engineering(df)      
    plot_eda(df, PLOTS_DIR)
    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nتم حفظ الداتا النهائية: {CLEAN_PATH}")
    print(f"الحجم النهائي: {df.shape[0]:,} row x {df.shape[1]} عمود")
    print(f"عدد المباني: {df['building_id'].nunique()}")
    