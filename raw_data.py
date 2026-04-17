import numpy as np 
import pandas as pd


train_data = r"C:\Users\a\Desktop\ml_project\train.csv"
weather_data = r"C:\Users\a\Desktop\ml_project\weather_train.csv"
building_data = r"C:\Users\a\Desktop\ml_project\building_metadata.csv"

df_t = pd.read_csv(train_data)
df_m = pd.read_csv(building_data)
df_w = pd.read_csv(weather_data)

# كام row عند كل مبنى؟
building_counts = df_t.groupby('building_id')['meter_reading'].count().reset_index()
building_counts.columns = ['building_id', 'row_count']

# اختار المباني الأكتر اكتمالاً - فوق 8000 row (يعني ~year كاملة)
complete_buildings = building_counts[building_counts['row_count'] >= 8000]
print(f"عدد المباني الكاملة: {len(complete_buildings)}")

# اختار 150 مبنى بشكل عشوائي من الكاملة دي
np.random.seed(42)  # عشان النتيجة تتكرر
selected_ids = complete_buildings['building_id'].sample(150).values

# فلتر الترين على المباني دي بس
df_t_filtered = df_t[df_t['building_id'].isin(selected_ids)]
print(f"عدد الـ rows بعد الفلترة: {len(df_t_filtered):,}")

# دمج train مع building metadata
df = df_t_filtered.merge(df_m, on='building_id', how='left')

# دمج مع weather على site_id + timestamp
df = df.merge(df_w, on=['site_id', 'timestamp'], how='left')

print(f"Shape بعد الدمج: {df.shape}")
print(f"\nأسماء الأعمدة:\n{df.columns.tolist()}")
print(f"\nأول نظرة على الداتا:")
print(df.head())
print(f"\nمعلومات الأعمدة والـ dtypes:")
print(df.info())


#  Data Understanding 
print("=" * 60)
print("1. Missing Values")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'count': missing, 'percent': missing_pct})
print(missing_df[missing_df['count'] > 0])

print("\n" + "=" * 60)
print("2. meter_reading — إحصائيات أساسية")
print("=" * 60)
print(df['meter_reading'].describe())
print(f"\nعدد القيم = 0: {(df['meter_reading'] == 0).sum():,}")
print(f"نسبتها: {(df['meter_reading'] == 0).mean() * 100:.2f}%")
print(f"عدد القيم السالبة: {(df['meter_reading'] < 0).sum():,}")

print("\n" + "=" * 60)
print("3. توزيع أنواع العدادات")
print("=" * 60)
meter_map = {0: 'electricity', 1: 'chilledwater', 2: 'steam', 3: 'hotwater'}
print(df['meter'].value_counts().rename(meter_map))

print("\n" + "=" * 60)
print("4. توزيع primary_use")
print("=" * 60)
print(df['primary_use'].value_counts())

print("\n" + "=" * 60)
print("5. timestamp — نطاق الزمن")
print("=" * 60)
df['timestamp'] = pd.to_datetime(df['timestamp'])
print(f"من: {df['timestamp'].min()}")
print(f"إلى: {df['timestamp'].max()}")

print("\n" + "=" * 60)
print("6. year_built و floor_count")
print("=" * 60)
print(df[['year_built', 'floor_count']].describe())

# 1. حذف floor_count
df.drop(columns=['floor_count'], inplace=True)
print("تم حذف floor_count ✓")

# 2. year_built → building_age
df['building_age'] = 2016 - df['year_built']
median_age = df['building_age'].median()
df['building_age'] = df['building_age'].fillna(median_age)  
df.drop(columns=['year_built'], inplace=True)
print(f"تم تحويل year_built لـ building_age ✓")
print(f"الـ median اللي اتملت بيه: {median_age} سنة")
print(df['building_age'].describe())

# 3. interpolation لأعمدة الطقس 
weather_cols = ['air_temperature', 'dew_temperature', 
                'sea_level_pressure', 'wind_speed', 
                'wind_direction', 'cloud_coverage']

df = df.sort_values(['site_id', 'timestamp'])

for col in weather_cols:
    df[col] = df.groupby('site_id')[col].transform(
        lambda x: x.interpolate(method='linear', limit_direction='both')
    )

# 4. precip_depth_1_hr الناقص = 0 (مش بيمطر)
df['precip_depth_1_hr'] = df['precip_depth_1_hr'].fillna(0)

# تحقق
print("Missing values بعد المعالجة:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\n الناتج فاضيش missing values ")

# إصلاح الباقي بعد الـ interpolation
for col in ['cloud_coverage', 'sea_level_pressure']:
    df[col] = df.groupby('site_id')[col].transform(
        lambda x: x.fillna(x.median())
    )

# نتحقق اخر مرة
missing_after = df.isnull().sum()
missing_after = missing_after[missing_after > 0]

if len(missing_after) == 0:
    print("✓ مفيش missing values خالص!")
else:
    print("المتبقي:")
    print(missing_after)

    # حل بديل - نعبي بالـ median العام للعمود كله
df['cloud_coverage'] = df['cloud_coverage'].fillna(df['cloud_coverage'].median())
df['sea_level_pressure'] = df['sea_level_pressure'].fillna(df['sea_level_pressure'].median())

# تحقق نهائي
missing_after = df.isnull().sum()
missing_after = missing_after[missing_after > 0]

if len(missing_after) == 0:
    print("✓ مفيش missing values خالص!")
else:
    print("المتبقي:")
    print(missing_after)

    print("=" * 60)
print("فحص الـ Zero Readings المتتالية")
print("=" * 60)

# نرتب الداتا
df = df.sort_values(['building_id', 'meter', 'timestamp'])

# نحسب كام صفر متتالي عند كل مبنى وعداد
df['is_zero'] = (df['meter_reading'] == 0).astype(int)
df['zero_streak'] = df.groupby(['building_id', 'meter'])['is_zero'].transform(
    lambda x: x * (x.groupby((x != x.shift()).cumsum()).cumcount() + 1)
)

# كام row عندها أكتر من 24 صفر متتالي
bad_zeros = (df['zero_streak'] > 24).sum()
print(f"Rows فيها أكتر من 24 صفر متتالي: {bad_zeros:,}")
print(f"نسبتها: {bad_zeros/len(df)*100:.2f}%")

print("\n" + "=" * 60)
print("فحص الـ Outliers في meter_reading")
print("=" * 60)

# نحسب IQR لكل نوع عداد
for meter_type in df['meter'].unique():
    subset = df[df['meter'] == meter_type]['meter_reading']
    Q1 = subset.quantile(0.25)
    Q3 = subset.quantile(0.75)
    IQR = Q3 - Q1
    upper = Q3 + 3 * IQR
    outliers = (subset > upper).sum()
    meter_name = {0:'electricity', 1:'chilledwater', 2:'steam', 3:'hotwater'}[meter_type]
    print(f"{meter_name}: upper limit = {upper:.1f} | outliers = {outliers:,} ({outliers/len(subset)*100:.2f}%)")

    # 5. حذف الـ zero streaks الأكتر من 24 ساعة
df = df[df['zero_streak'] <= 24]

# نحذف الأعمدة المساعدة
df.drop(columns=['is_zero', 'zero_streak'], inplace=True)
print(f"✓ تم حذف zero streaks | الـ rows المتبقية: {len(df):,}")

# 6. Capping الـ outliers لكل نوع عداد
for meter_type in df['meter'].unique():
    mask = df['meter'] == meter_type
    Q1 = df.loc[mask, 'meter_reading'].quantile(0.25)
    Q3 = df.loc[mask, 'meter_reading'].quantile(0.75)
    IQR = Q3 - Q1
    upper = Q3 + 3 * IQR
    df.loc[mask, 'meter_reading'] = df.loc[mask, 'meter_reading'].clip(upper=upper)
    meter_name = {0:'electricity', 1:'chilledwater', 2:'steam', 3:'hotwater'}[meter_type]
    print(f"✓ {meter_name}: تم الـ capping عند {upper:.1f}")

print(f"\nشكل الداتا النهائي بعد التنظيف: {df.shape}")
print(f"\nإحصائيات meter_reading بعد الـ capping:")
print(df['meter_reading'].describe())

print("*************************************************************")

# 7. استنتاج ساعات العمل
df['hour'] = df['timestamp'].dt.hour
df['day_of_week'] = df['timestamp'].dt.dayofweek  # 0=Monday, 6=Sunday
df['month'] = df['timestamp'].dt.month
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

# ساعات العمل = من 8 صبح لـ 6 مساء في أيام الأسبوع
df['is_working_hour'] = (
    (df['hour'] >= 8) & 
    (df['hour'] <= 18) & 
    (df['is_weekend'] == 0)
).astype(int)

print("✓ تم استنتاج ساعات العمل")
print(f"\nتوزيع is_working_hour:")
print(df['is_working_hour'].value_counts())
print(f"\nتوزيع is_weekend:")
print(df['is_weekend'].value_counts())
print(f"\nعينة من الأعمدة الجديدة:")
print(df[['timestamp', 'hour', 'day_of_week', 'month', 
          'is_weekend', 'is_working_hour']].head(10))


# نشوف الـ sites الموجودة في الـ 150 مبنى بتاعتنا
print("الـ sites الموجودة في داتانا:")
print(df[['site_id', 'building_id']].drop_duplicates()
      .groupby('site_id')['building_id'].count()
      .reset_index()
      .rename(columns={'building_id': 'عدد المباني'}))

print("*************************************************************")

print("=" * 60)
print("المراجعة النهائية")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nMissing Values:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing[missing > 0].any() else "✓ مفيش missing values")
print(f"\nإحصائيات meter_reading:")
print(df['meter_reading'].describe())
print(f"\nتوزيع primary_use:")
print(df['primary_use'].value_counts())

# حفظ الداتا النظيفة
output_path = r"C:\Users\a\Desktop\ml_project\clean_data.csv"
df.to_csv(output_path, index=False)
print(f"\n✓ تم حفظ الداتا النظيفة في: {output_path}")
print(f"✓ الحجم النهائي: {df.shape[0]:,} row × {df.shape[1]} عمود")

print("*************************************************************")

import matplotlib.pyplot as plt
import seaborn as sns

# إعداد الشكل العام
plt.rcParams['figure.figsize'] = (12, 5)
sns.set_theme(style='whitegrid')

# 1. توزيع الاستهلاك لكل نوع عداد
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

meter_map = {0: 'Electricity', 1: 'Chilled Water', 2: 'Steam', 3: 'Hot Water'}
df['meter_name'] = df['meter'].map(meter_map)

# عدد الـ readings لكل نوع
df['meter_name'].value_counts().plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('عدد القراءات لكل نوع عداد')
axes[0].set_xlabel('نوع العداد')
axes[0].set_ylabel('العدد')
axes[0].tick_params(axis='x', rotation=45)

# متوسط الاستهلاك لكل نوع
df.groupby('meter_name')['meter_reading'].mean().plot(kind='bar', ax=axes[1], color='coral')
axes[1].set_title('متوسط الاستهلاك لكل نوع عداد')
axes[1].set_xlabel('نوع العداد')
axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(r"C:\Users\a\Desktop\ml_project\eda_01_meter_distribution.png", dpi=150)
plt.show()
print("✓ تم حفظ الرسم الأول")

# 2. الاستهلاك على مدار اليوم
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# متوسط الاستهلاك لكل ساعة
df.groupby('hour')['meter_reading'].mean().plot(
    ax=axes[0], color='steelblue', marker='o')
axes[0].set_title('متوسط الاستهلاك على مدار اليوم')
axes[0].set_xlabel('الساعة')
axes[0].set_ylabel('متوسط الاستهلاك (kWh)')
axes[0].axvspan(8, 18, alpha=0.1, color='green', label='ساعات العمل')
axes[0].legend()

# متوسط الاستهلاك لكل يوم في الأسبوع
day_map = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri', 5:'Sat', 6:'Sun'}
df['day_name'] = df['day_of_week'].map(day_map)
day_order = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
df.groupby('day_name')['meter_reading'].mean().reindex(day_order).plot(
    kind='bar', ax=axes[1], color='coral')
axes[1].set_title('متوسط الاستهلاك لكل يوم في الأسبوع')
axes[1].set_xlabel('اليوم')
axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(r"C:\Users\a\Desktop\ml_project\eda_02_time_patterns.png", dpi=150)
plt.show()
print("✓ تم حفظ الرسم التاني")

# 3. علاقة الطقس بالاستهلاك
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# علاقة درجة الحرارة بالاستهلاك
axes[0].scatter(df['air_temperature'], df['meter_reading'], 
                alpha=0.01, color='steelblue', s=1)
axes[0].set_title('علاقة درجة الحرارة بالاستهلاك')
axes[0].set_xlabel('درجة الحرارة (°C)')
axes[0].set_ylabel('الاستهلاك (kWh)')

# متوسط الاستهلاك لكل شهر
month_map = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
             7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
df['month_name'] = df['month'].map(month_map)
month_order = list(month_map.values())
df.groupby('month_name')['meter_reading'].mean().reindex(month_order).plot(
    kind='bar', ax=axes[1], color='coral')
axes[1].set_title('متوسط الاستهلاك لكل شهر')
axes[1].set_xlabel('الشهر')
axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(r"C:\Users\a\Desktop\ml_project\eda_03_weather_patterns.png", dpi=150)
plt.show()
print("✓ تم حفظ الرسم التالت")

# 4. الاستهلاك حسب نوع المبنى
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# متوسط الاستهلاك لكل نوع مبنى
building_consumption = df.groupby('primary_use')['meter_reading'].mean().sort_values(ascending=True)
building_consumption.plot(kind='barh', ax=axes[0], color='steelblue')
axes[0].set_title('متوسط الاستهلاك لكل نوع مبنى')
axes[0].set_xlabel('متوسط الاستهلاك (kWh)')
axes[0].set_ylabel('نوع المبنى')

# Correlation بين المتغيرات الرقمية
numeric_cols = ['meter_reading', 'air_temperature', 'dew_temperature',
                'wind_speed', 'square_feet', 'building_age', 
                'hour', 'is_working_hour', 'is_weekend']
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', 
            cmap='coolwarm', ax=axes[1], 
            annot_kws={'size': 8})
axes[1].set_title('Correlation Matrix')
plt.tight_layout()
plt.savefig(r"C:\Users\a\Desktop\ml_project\eda_04_building_correlation.png", dpi=150)
plt.show()
print("✓ تم حفظ الرسم الرابع")

# ملخص نهائي
print("=" * 60)
print("ملخص EDA — AI-Driven ESG & Carbon Footprint System")
print("=" * 60)
print(f"\n حجم الداتا النهائية: {df.shape[0]:,} row × {df.shape[1]} عمود")
print(f"\n عدد المباني: {df['building_id'].nunique()}")
print(f" عدد الـ Sites: {df['site_id'].nunique()}")
print(f" أنواع العدادات: {df['meter'].nunique()}")
print(f" الفترة الزمنية: {df['timestamp'].min()} → {df['timestamp'].max()}")

print("\n أهم الـ Insights:")
print("  1. Electricity الأكتر انتشاراً (63% من القراءات)")
print("  2. Steam الأعلى استهلاكاً رغم قلة عدده")
print("  3. الذروة عند الساعة 2-3 بعد الظهر")
print("  4. الصيف (يونيو-أغسطس) الأعلى استهلاكاً")
print("  5. square_feet أقوى feature (correlation = 0.36)")
print("  6. Utility وEducation أعلى المباني استهلاكاً")

print("\n الداتا جاهزة للـ Feature Engineering والـ Modeling")
#فلترة المباني اللي بتمثل شركات ومصانع بس
factory_types = ['Office', 'Technology/science', 'Warehouse/storage', 'Utility']
df = df[df['primary_use'].isin(factory_types)]

print(f"✓ تم الفلترة")
print(f"الـ rows المتبقية: {len(df):,}")
print(f"عدد المباني: {df['building_id'].nunique()}")
print(f"\nتوزيع الأنواع:")
print(df['primary_use'].value_counts())

def occupancy_rate(hour, is_weekend):
    if is_weekend:
        return 0.1  # شركات ومصانع مش شغالة الويكند غالباً
    if 0 <= hour < 7:
        return 0.0   # ليل
    elif 7 <= hour < 9:
        return 0.4   # بداية الدوام
    elif 9 <= hour < 17:
        return 1.0   # ذروة الشغل
    elif 17 <= hour < 19:
        return 0.4   # انصراف
    else:
        return 0.0   # بعد الدوام

df['occupancy_rate'] = df.apply(
    lambda row: occupancy_rate(row['hour'], row['is_weekend']), axis=1
)

print("✓ تم إضافة occupancy_rate")
print(df['occupancy_rate'].value_counts())

# حفظ الداتا النهائية
output_path = r"C:\Users\a\Desktop\ml_project\clean_data_final.csv"
df.to_csv(output_path, index=False)
print(f"\n✓ تم حفظ الداتا النهائية في: {output_path}")
print(f"✓ الحجم النهائي: {df.shape[0]:,} row × {df.shape[1]} عمود")
print(f"\nالأعمدة النهائية:")
print(df.columns.tolist())


import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['figure.figsize'] = (12, 5)
sns.set_theme(style='whitegrid')
save_path = r"C:\Users\a\Desktop\ml_project\\"

# ======== الرسم 1 ========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
meter_map = {0: 'Electricity', 1: 'Chilled Water', 2: 'Steam', 3: 'Hot Water'}
df['meter_name'] = df['meter'].map(meter_map)

df['meter_name'].value_counts().plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title('عدد القراءات لكل نوع عداد')
axes[0].set_xlabel('نوع العداد')
axes[0].set_ylabel('العدد')
axes[0].tick_params(axis='x', rotation=45)

df.groupby('meter_name')['meter_reading'].mean().plot(kind='bar', ax=axes[1], color='coral')
axes[1].set_title('متوسط الاستهلاك لكل نوع عداد')
axes[1].set_xlabel('نوع العداد')
axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(save_path + 'eda_01_meter_distribution.png', dpi=150)
plt.close()
print("✓ رسم 1")

# ======== الرسم 2 ========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df.groupby('hour')['meter_reading'].mean().plot(
    ax=axes[0], color='steelblue', marker='o')
axes[0].set_title('متوسط الاستهلاك على مدار اليوم')
axes[0].set_xlabel('الساعة')
axes[0].set_ylabel('متوسط الاستهلاك (kWh)')
axes[0].axvspan(8, 18, alpha=0.1, color='green', label='ساعات العمل')
axes[0].legend()

day_map = {0:'Mon',1:'Tue',2:'Wed',3:'Thu',4:'Fri',5:'Sat',6:'Sun'}
df['day_name'] = df['day_of_week'].map(day_map)
day_order = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
df.groupby('day_name')['meter_reading'].mean().reindex(day_order).plot(
    kind='bar', ax=axes[1], color='coral')
axes[1].set_title('متوسط الاستهلاك لكل يوم في الأسبوع')
axes[1].set_xlabel('اليوم')
axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(save_path + 'eda_02_time_patterns.png', dpi=150)
plt.close()
print("✓ رسم 2")

# ======== الرسم 3 ========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(df['air_temperature'], df['meter_reading'],
                alpha=0.01, color='steelblue', s=1)
axes[0].set_title('علاقة درجة الحرارة بالاستهلاك')
axes[0].set_xlabel('درجة الحرارة (°C)')
axes[0].set_ylabel('الاستهلاك (kWh)')

month_map = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
             7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
df['month_name'] = df['month'].map(month_map)
month_order = list(month_map.values())
df.groupby('month_name')['meter_reading'].mean().reindex(month_order).plot(
    kind='bar', ax=axes[1], color='coral')
axes[1].set_title('متوسط الاستهلاك لكل شهر')
axes[1].set_xlabel('الشهر')
axes[1].set_ylabel('متوسط الاستهلاك (kWh)')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(save_path + 'eda_03_weather_patterns.png', dpi=150)
plt.close()
print("✓ رسم 3")

#======== الرسم 4 ========
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
df.groupby('primary_use')['meter_reading'].mean().sort_values().plot(
    kind='barh', ax=axes[0], color='steelblue')
axes[0].set_title('متوسط الاستهلاك لكل نوع مبنى')
axes[0].set_xlabel('متوسط الاستهلاك (kWh)')

numeric_cols = ['meter_reading', 'air_temperature', 'dew_temperature',
                'wind_speed', 'square_feet', 'building_age',
                'hour', 'is_working_hour', 'is_weekend', 'occupancy_rate']
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f',
            cmap='coolwarm', ax=axes[1], annot_kws={'size': 8})
axes[1].set_title('Correlation Matrix')
plt.tight_layout()
plt.savefig(save_path + 'eda_04_building_correlation.png', dpi=150)
plt.close()
print("✓ رسم 4")

print("\n كل الرسوم اتحفظت!")

print("=" * 60)
print(" إحصائيات الداتا النهائية")
print("=" * 60)
print(f"\n الحجم: {df.shape[0]:,} row × {df.shape[1]} عمود")
print(f" عدد المباني: {df['building_id'].nunique()}")
print(f" عدد الـ Sites: {df['site_id'].nunique()}")
print(f" أنواع العدادات: {df['meter'].nunique()}")
print(f"من: {df['timestamp'].min()} → {df['timestamp'].max()}")

print("\n" + "=" * 60)
print("Missing Values")
print("=" * 60)
missing = df.isnull().sum()
print(missing[missing > 0] if missing[missing > 0].any() else "g مفيش missing values")

print("\n" + "=" * 60)
print("إحصائيات الأعمدة الرقمية")
print("=" * 60)
print(df.describe().round(2))

print("\n" + "=" * 60)
print("توزيع نوع المبنى")
print("=" * 60)
print(df['primary_use'].value_counts())

print("\n" + "=" * 60)
print("توزيع نوع العداد")
print("=" * 60)
print(df['meter'].value_counts().rename({0:'Electricity', 1:'Chilled Water', 
                                          2:'Steam', 3:'Hot Water'}))




