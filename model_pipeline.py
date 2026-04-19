# ============================================================
# model_pipeline_v3.py
# Updated Metrics:
# MAE / RMSE / MAPE
# Advanced GridSearch
# Polynomial Degrees Expanded
# RF/XGB Search Expanded
# Save Best Model
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error

from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "clean_data_final.csv")


# ============================================================
# LOAD DATA
# ============================================================
def load_data():

    df = pd.read_csv(DATA_PATH)

    print("=" * 60)
    print("DATA LOADED")
    print("=" * 60)
    print(df.shape)

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================
def prepare_data(df):

    y = df["meter_reading"]

    X = df.drop(columns=["meter_reading"])

    if "timestamp" in X.columns:
        X = X.drop(columns=["timestamp"])

    X = pd.get_dummies(X, columns=["primary_use"], drop_first=True)

    # save columns
    joblib.dump(X.columns.tolist(), "model_columns.pkl")

    return X, y


# ============================================================
# SPLIT
# ============================================================
def split_data(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )


# ============================================================
# SAFE MAPE
# ============================================================
def safe_mape(y_true, y_pred):

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mask = y_true != 0

    return np.mean(
        np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    ) * 100


# ============================================================
# EVALUATE
# ============================================================
def evaluate(name, y_test, pred):

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mape = safe_mape(y_test, pred)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("MAPE:", round(mape, 2), "%")

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }


# ============================================================
# 1. LINEAR
# ============================================================
def run_linear(X_train, X_test, y_train, y_test):

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)

    result = evaluate("Linear Regression", y_test, pred)

    joblib.dump(pipe, "linear.pkl")

    return result, pipe


# ============================================================
# 2. POLYNOMIAL
# ============================================================
def run_poly(X_train, X_test, y_train, y_test):

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures()),
        ("model", LinearRegression())
    ])

    params = {
        "poly__degree": [2, 3, 4],
        "poly__include_bias": [False]
    }

    grid = GridSearchCV(
        pipe,
        params,
        cv=3,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best = grid.best_estimator_

    print("Best Params:", grid.best_params_)

    pred = best.predict(X_test)

    result = evaluate("Polynomial Regression", y_test, pred)

    joblib.dump(best, "polynomial.pkl")

    return result, best


# ============================================================
# 3. RANDOM FOREST
# ============================================================
def run_rf(X_train, X_test, y_train, y_test):

    model = RandomForestRegressor(random_state=42, n_jobs=-1)

    params = {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(
        model,
        params,
        cv=3,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best = grid.best_estimator_

    print("Best Params:", grid.best_params_)

    pred = best.predict(X_test)

    result = evaluate("Random Forest", y_test, pred)

    joblib.dump(best, "rf.pkl")

    return result, best


# ============================================================
# 4. XGBOOST
# ============================================================
def run_xgb(X_train, X_test, y_train, y_test):

    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=42
    )

    params = {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.1]
    }

    grid = GridSearchCV(
        model,
        params,
        cv=3,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best = grid.best_estimator_

    print("Best Params:", grid.best_params_)

    pred = best.predict(X_test)

    result = evaluate("XGBoost", y_test, pred)

    joblib.dump(best, "xgb.pkl")

    return result, best


# ============================================================
# COMPARE
# ============================================================
def compare_models(results, models):

    df = pd.DataFrame(results)

    # الأفضل أقل MAE
    df = df.sort_values(by="MAE", ascending=True)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(df)

    df.to_csv("model_results.csv", index=False)

    best_name = df.iloc[0]["Model"]

    best_model = models[best_name]

    joblib.dump(best_model, "best_model.pkl")

    print("\nBEST MODEL =", best_name)


# ============================================================
# MAIN
# ============================================================
def main():

    df = load_data()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    results = []
    models = {}

    r1, m1 = run_linear(X_train, X_test, y_train, y_test)
    results.append(r1)
    models["Linear Regression"] = m1

    r2, m2 = run_poly(X_train, X_test, y_train, y_test)
    results.append(r2)
    models["Polynomial Regression"] = m2

    r3, m3 = run_rf(X_train, X_test, y_train, y_test)
    results.append(r3)
    models["Random Forest"] = m3

    r4, m4 = run_xgb(X_train, X_test, y_train, y_test)
    results.append(r4)
    models["XGBoost"] = m4

    compare_models(results, models)


if __name__ == "__main__":
    main()