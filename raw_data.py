import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# المسارات
# ============================================================
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH    = os.path.join(BASE_DIR, 'train.csv')
WEATHER_PATH  = os.path.join(BASE_DIR, 'weather_train.csv')
BUILDING_PATH = os.path.join(BASE_DIR, 'building_metadata.csv')
CLEAN_PATH    = os.path.join(BASE_DIR, 'clean_data_final.csv')
PLOTS_DIR     = BASE_DIR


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
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # --- Sorting + Integrity ---
    df = df.sort_values(['building_id', 'meter', 'timestamp']).reset_index(drop=True)
    print("تم الـ sort على building_id, meter, timestamp")

    # --- حذف floor_count ---
    df.drop(columns=['floor_count'], inplace=True)

    # --- year_built الى building_age ---
    df['building_age'] = 2016 - df['year_built']
    median_age = df['building_age'].median()
    df['building_age'] = df['building_age'].fillna(median_age)
    df.drop(columns=['year_built'], inplace=True)
    print(f"تم تحويل year_built الى building_age | median = {median_age}")

    # --- Missing Values Strategy ---
    weather_cols = ['air_temperature', 'dew_temperature',
                    'sea_level_pressure', 'wind_speed',
                    'wind_direction', 'cloud_coverage']

    df = df.sort_values(['site_id', 'timestamp'])

    # missing indicator columns قبل التعبئة
    for col in weather_cols:
        if df[col].isnull().sum() > 0:
            df[f'{col}_missing'] = df[col].isnull().astype(int)

    # interpolation time-based لكل site
    for col in weather_cols:
        df[col] = df.groupby('site_id')[col].transform(
            lambda x: x.interpolate(method='linear', limit_direction='both')
        )

    # forward fill + backward fill للمتبقي
    for col in weather_cols:
        df[col] = df.groupby('site_id')[col].transform(
            lambda x: x.ffill().bfill()
        )

    # median للمتبقي بعد كل ده
    for col in ['cloud_coverage', 'sea_level_pressure']:
        df[col] = df[col].fillna(df[col].median())

    df['precip_depth_1_hr'] = df['precip_depth_1_hr'].fillna(0)

    print("\nMissing Values بعد المعالجة:")
    missing_after = df.isnull().sum()
    missing_after = missing_after[missing_after > 0]
    print("مفيش missing values" if len(missing_after) == 0 else missing_after)

    # --- Zero Streaks ---
    df = df.sort_values(['building_id', 'meter', 'timestamp'])
    df['is_zero'] = (df['meter_reading'] == 0).astype(int)
    df['zero_streak'] = df.groupby(['building_id', 'meter'])['is_zero'].transform(
        lambda x: x * (x.groupby((x != x.shift()).cumsum()).cumcount() + 1)
    )
    before = len(df)
    df = df[df['zero_streak'] <= 24]
    df.drop(columns=['is_zero', 'zero_streak'], inplace=True)
    print(f"تم حذف zero streaks | تم حذف {before - len(df):,} row")

    # --- Outliers per meter per season ---
    df['season'] = df['timestamp'].dt.month.map({
        12: 'winter', 1: 'winter',  2: 'winter',
        3:  'spring', 4: 'spring',  5: 'spring',
        6:  'summer', 7: 'summer',  8: 'summer',
        9:  'fall',   10: 'fall',   11: 'fall'
    })

    meter_name_map = {0: 'electricity', 1: 'chilledwater', 2: 'steam', 3: 'hotwater'}
    print("\nOutliers per meter per season:")
    for meter_type in sorted(df['meter'].unique()):
        for season in ['winter', 'spring', 'summer', 'fall']:
            mask = (df['meter'] == meter_type) & (df['season'] == season)
            if mask.sum() == 0:
                continue
            Q1    = df.loc[mask, 'meter_reading'].quantile(0.25)
            Q3    = df.loc[mask, 'meter_reading'].quantile(0.75)
            upper = Q3 + 3 * (Q3 - Q1)
            count = (df.loc[mask, 'meter_reading'] > upper).sum()
            df.loc[mask, 'meter_reading'] = df.loc[mask, 'meter_reading'].clip(upper=upper)
            print(f"  {meter_name_map[meter_type]} | {season}: upper={upper:.1f} | outliers={count:,}")

    df['meter_reading_log'] = np.log1p(df['meter_reading'])
    df.drop(columns=['season'], inplace=True)
    print("تم اضافة meter_reading_log")

    # --- اعمدة زمنية ---
    df['hour']            = df['timestamp'].dt.hour
    df['day_of_week']     = df['timestamp'].dt.dayofweek
    df['month']           = df['timestamp'].dt.month
    df['is_weekend']      = (df['day_of_week'] >= 5).astype(int)
    df['is_working_hour'] = (
        (df['hour'] >= 8) & (df['hour'] <= 18) & (df['is_weekend'] == 0)
    ).astype(int)
    print("تم استنتاج اعمدة الوقت")

    # --- فلترة شركات ومصانع ---
    factory_types = ['Office', 'Technology/science',
                     'Warehouse/storage', 'Utility', 'Services']
    df = df[df['primary_use'].isin(factory_types)]
    print(f"تم الفلترة | المباني: {df['building_id'].nunique()}")

    # --- occupancy_rate ---
    def get_occupancy(hour, is_weekend):
        if is_weekend:
            return 0.1
        if hour < 7:    return 0.0
        elif hour < 9:  return 0.4
        elif hour < 17: return 1.0
        elif hour < 19: return 0.4
        else:           return 0.0

    df['occupancy_rate'] = df.apply(
        lambda row: get_occupancy(row['hour'], row['is_weekend']), axis=1
    )

    # --- sort نهائي ---
    df = df.sort_values(['building_id', 'meter', 'timestamp']).reset_index(drop=True)

    print(f"\nالحجم النهائي: {df.shape[0]:,} row x {df.shape[1]} عمود")
    print(f"Missing values المتبقية: {df.isnull().sum().sum()}")
    return df


# ============================================================
# 4. رسوم EDA
# ============================================================
def plot_eda(df, plots_dir):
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

    # --- Lag Features ---
    df = df.sort_values(['building_id', 'meter', 'timestamp']).reset_index(drop=True)

    for lag in [1, 24, 168]:
        df[f'lag_{lag}'] = df.groupby(['building_id', 'meter'])['meter_reading'].transform(
            lambda x: x.shift(lag)
        )

    # rolling mean و std مع shift(1) قبلهم
    df['rolling_mean_24'] = df.groupby(['building_id', 'meter'])['meter_reading'].transform(
        lambda x: x.shift(1).rolling(24, min_periods=1).mean()
    )
    df['rolling_std_24'] = df.groupby(['building_id', 'meter'])['meter_reading'].transform(
        lambda x: x.shift(1).rolling(24, min_periods=1).std()
    )
    print("تم اضافة Lag Features")

    # --- Cyclical Time Encoding ---
    df['hour_sin']        = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']        = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin']         = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos']         = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin']       = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos']       = np.cos(2 * np.pi * df['month'] / 12)
    print("تم اضافة Cyclical Time Encoding")

    # --- Interaction Features ---
    df['temp_x_occupancy']       = df['air_temperature']  * df['occupancy_rate']
    df['sqft_x_occupancy']       = df['square_feet']      * df['occupancy_rate']
    df['age_x_meter']            = df['building_age']     * df['meter']
    df['humidity_x_temperature'] = df['dew_temperature']  * df['air_temperature']
    print("تم اضافة Interaction Features")

    # تعبئة الـ NaN الناتجة من الـ lag في اول الـ rows
    lag_cols = ['lag_1', 'lag_24', 'lag_168', 'rolling_mean_24', 'rolling_std_24']
    for col in lag_cols:
        df[col] = df[col].fillna(0)

    print(f"\nالحجم بعد Feature Engineering: {df.shape[0]:,} row x {df.shape[1]} عمود")
    print(f"Missing values المتبقية: {df.isnull().sum().sum()}")
    return df


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    df = load_data(TRAIN_PATH, WEATHER_PATH, BUILDING_PATH)
    explore_data(df)
    df = clean_data(df)
    df = feature_engineering(df)      
    plot_eda(df, PLOTS_DIR)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nتم حفظ الداتا النهائية: {CLEAN_PATH}")
    print(f"الحجم النهائي: {df.shape[0]:,} row x {df.shape[1]} عمود")
    print(f"عدد المباني: {df['building_id'].nunique()}")
    