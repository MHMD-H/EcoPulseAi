# ============================================================
# FINAL CLEAN PIPELINE (Modular + Production)
# + Log Transform
# + Naive Baseline
# + Feature Importance
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import joblib
import optuna
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

# ============================================================
# PATH
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "DataDetox100%.csv")

# ============================================================
# LOAD
# ============================================================
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    return df

# ============================================================
# SPLIT (TIME BASED)
# ============================================================
def split_data(df):
    split = int(len(df) * 0.8)
    return df.iloc[:split], df.iloc[split:]

# ============================================================
# PIPELINE
# ============================================================
def build_pipeline(model, X):

    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model)
    ])

    return pipe

# ============================================================
# METRICS
# ============================================================
def evaluate(name, y, pred):

    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))

    print("\n" + "="*50)
    print(name)
    print("="*50)
    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    return {"Model": name, "MAE": mae, "RMSE": rmse}

# ============================================================
# BASELINE (Mean)
# ============================================================
def run_baseline(y_train, y_test):

    mean_val = y_train.mean()
    pred = np.full(len(y_test), mean_val)

    mae = mean_absolute_error(y_test, pred)

    print("\nBaseline (Mean) MAE:", round(mae, 4))

    return {"Model": "Baseline Mean", "MAE": mae}

# ============================================================
# NAIVE BASELINE (Last Value) ✅ FIXED
# ============================================================
def run_naive_baseline(train, test):

    last_val = train["meter_reading"].iloc[-1]
    pred = np.full(len(test), last_val)

    mae = mean_absolute_error(test["meter_reading"], pred)

    print("\nNaive Baseline (Last Value) MAE:", round(mae, 4))

    return {"Model": "Naive Last", "MAE": mae}

# ============================================================
# LOG TRANSFORM
# ============================================================
def log_transform(y):
    return np.log1p(y)

def inverse_log(y):
    return np.expm1(y)

# ============================================================
# RANDOM FOREST
# ============================================================
def run_random_forest(X_train, y_train, X_test, y_test):

    print("\nRunning Random Forest ...")

    y_train_log = log_transform(y_train)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "max_depth": trial.suggest_int("max_depth", 10, 30)
        }

        model = RandomForestRegressor(**params, n_jobs=-1)
        pipe = build_pipeline(model, X_train)

        tscv = TimeSeriesSplit(n_splits=3)
        scores = []

        for tr, val in tscv.split(X_train):
            pipe.fit(X_train.iloc[tr], y_train_log.iloc[tr])
            pred = inverse_log(pipe.predict(X_train.iloc[val]))
            scores.append(mean_absolute_error(y_train.iloc[val], pred))

        return np.mean(scores)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=15)

    best_model = RandomForestRegressor(**study.best_params, n_jobs=-1)

    pipe = build_pipeline(best_model, X_train)
    pipe.fit(X_train, y_train_log)

    pred = inverse_log(pipe.predict(X_test))

    joblib.dump(pipe, "rf.pkl")

    return evaluate("Random Forest", y_test, pred), pipe

# ============================================================
# XGBOOST
# ============================================================
def run_xgboost(X_train, y_train, X_test, y_test):

    print("\nRunning XGBoost ...")

    y_train_log = log_transform(y_train)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("lr", 0.01, 0.2)
        }

        model = XGBRegressor(**params, objective="reg:squarederror")
        pipe = build_pipeline(model, X_train)

        tscv = TimeSeriesSplit(n_splits=3)
        scores = []

        for tr, val in tscv.split(X_train):
            pipe.fit(X_train.iloc[tr], y_train_log.iloc[tr])
            pred = inverse_log(pipe.predict(X_train.iloc[val]))
            scores.append(mean_absolute_error(y_train.iloc[val], pred))

        return np.mean(scores)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=15)

    best_model = XGBRegressor(**study.best_params, objective="reg:squarederror")

    pipe = build_pipeline(best_model, X_train)
    pipe.fit(X_train, y_train_log)

    pred = inverse_log(pipe.predict(X_test))

    joblib.dump(pipe, "xgb.pkl")

    return evaluate("XGBoost", y_test, pred), pipe

# ============================================================
# CATBOOST
# ============================================================
def run_catboost(X_train, y_train, X_test, y_test):

    print("\nRunning CatBoost ...")

    y_train_log = log_transform(y_train)

    def objective(trial):
        params = {
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "iterations": trial.suggest_int("iterations", 200, 400)
        }

        model = CatBoostRegressor(**params, verbose=0)
        pipe = build_pipeline(model, X_train)

        tscv = TimeSeriesSplit(n_splits=3)
        scores = []

        for tr, val in tscv.split(X_train):
            pipe.fit(X_train.iloc[tr], y_train_log.iloc[tr])
            pred = inverse_log(pipe.predict(X_train.iloc[val]))
            scores.append(mean_absolute_error(y_train.iloc[val], pred))

        return np.mean(scores)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=15)

    best_model = CatBoostRegressor(**study.best_params, verbose=0)

    pipe = build_pipeline(best_model, X_train)
    pipe.fit(X_train, y_train_log)

    pred = inverse_log(pipe.predict(X_test))

    joblib.dump(pipe, "cat.pkl")

    return evaluate("CatBoost", y_test, pred), pipe

# ============================================================
# FEATURE IMPORTANCE
# ============================================================
def feature_importance(model, X):

    try:
        importances = model.named_steps["model"].feature_importances_
        features = model.named_steps["prep"].get_feature_names_out()

        df = pd.DataFrame({
            "feature": features,
            "importance": importances
        }).sort_values("importance", ascending=False).head(20)

        print("\nTop Features:")
        print(df)

        plt.figure(figsize=(8,6))
        sns.barplot(data=df, x="importance", y="feature")
        plt.title("Feature Importance")
        plt.savefig("feature_importance.png")
        plt.close()

    except:
        print("Feature importance not available")

# ============================================================
# ERROR ANALYSIS
# ============================================================
def error_analysis(df_test, y_test, pred):

    df = df_test.copy()
    df["pred"] = pred
    df["error"] = y_test - pred

    print("\nTop Errors:")
    print(df.sort_values("error", key=abs, ascending=False).head(10))

    plt.figure()
    df.groupby("hour")["error"].mean().plot()
    plt.title("Error by Hour")
    plt.savefig("error_hour.png")
    plt.close()

    plt.figure()
    df.groupby("month")["error"].mean().plot()
    plt.title("Error by Month")
    plt.savefig("error_month.png")
    plt.close()

# ============================================================
# MAIN
# ============================================================
def main():

    df = load_data()

    train, test = split_data(df)

    X_train = train.drop(columns=["meter_reading", "timestamp", "meter_reading_log", "building_id", "site_id"])
    y_train = train["meter_reading"]

    X_test = test.drop(columns=["meter_reading", "timestamp", "meter_reading_log", "building_id", "site_id"])
    y_test = test["meter_reading"]

    results = []
    models = {}

    # Baselines
    results.append(run_baseline(y_train, y_test))
    results.append(run_naive_baseline(train, test))

    # Models
    r1, m1 = run_random_forest(X_train, y_train, X_test, y_test)
    results.append(r1)
    models["Random Forest"] = m1

    r2, m2 = run_xgboost(X_train, y_train, X_test, y_test)
    results.append(r2)
    models["XGBoost"] = m2

    r3, m3 = run_catboost(X_train, y_train, X_test, y_test)
    results.append(r3)
    models["CatBoost"] = m3

    df_results = pd.DataFrame(results).sort_values("MAE")

    print("\nFINAL RESULTS:\n", df_results)

    best_name = df_results.iloc[0]["Model"]
    best_model = models.get(best_name, None)

    if best_model:
        joblib.dump(best_model, "best_model.pkl")

        print("\nBEST MODEL =", best_name)

        pred = best_model.predict(X_test)

        feature_importance(best_model, X_train)
        error_analysis(test, y_test, pred)


if __name__ == "__main__":
    main()