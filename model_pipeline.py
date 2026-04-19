# ============================================================
# model_pipeline.py
# يعتمد على clean_data_final.csv الناتج من raw_data.py
# مسؤول عن:
# 1) Model Training
# 2) Model Prediction
# 3) Model Evaluation
# 4) Compare Models
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "clean_data_final.csv")


# ============================================================
# 1. Load Data
# ============================================================
def load_data(path):

    df = pd.read_csv(path)

    print("=" * 60)
    print("Data Loaded Successfully")
    print("=" * 60)
    print("Shape:", df.shape)

    return df


# ============================================================
# 2. Prepare Features
# ============================================================
def prepare_features(df):

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # target
    y = df["meter_reading"]

    # remove target
    X = df.drop(columns=["meter_reading"])

    # drop timestamp (already extracted features موجودة)
    X = X.drop(columns=["timestamp"])

    # convert categorical
    X = pd.get_dummies(X, columns=["primary_use"], drop_first=True)

    print("=" * 60)
    print("Features Prepared")
    print("=" * 60)
    print("X Shape:", X.shape)

    return X, y


# ============================================================
# 3. Split Data
# ============================================================
def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("=" * 60)
    print("Train / Test Split Done")
    print("=" * 60)
    print("Train:", X_train.shape)
    print("Test :", X_test.shape)

    return X_train, X_test, y_train, y_test


# ============================================================
# 4. Evaluate
# ============================================================
def evaluate_model(model_name, y_test, pred):

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    print("=" * 60)
    print(model_name)
    print("=" * 60)
    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2  :", round(r2, 4))

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }


# ============================================================
# 5. Linear Regression
# ============================================================
def run_linear_regression(X_train, X_test, y_train, y_test):

    print("\nRunning Linear Regression ...")

    model = LinearRegression()

    # Training
    model.fit(X_train, y_train)

    # Prediction
    pred = model.predict(X_test)

    # Evaluation
    result = evaluate_model("Linear Regression", y_test, pred)

    # Save
    joblib.dump(model, "linear_regression.pkl")

    return result

"""
# ============================================================
# 6. Random Forest + Grid Search
# ============================================================
def run_random_forest(X_train, X_test, y_train, y_test):

    print("\nRunning Random Forest ...")

    model = RandomForestRegressor(random_state=42, n_jobs=-1)

    params = {
        "n_estimators": [100, 150],
        "max_depth": [10, 20],
        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(
        estimator=model,
        param_grid=params,
        cv=3,
        scoring="r2",
        n_jobs=-1
    )

    # Training
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    print("Best Params:", grid.best_params_)

    # Prediction
    pred = best_model.predict(X_test)

    # Evaluation
    result = evaluate_model("Random Forest", y_test, pred)

    # Save
    joblib.dump(best_model, "random_forest.pkl")

    return result


# ============================================================
# 7. XGBoost + Grid Search
# ============================================================
def run_xgboost(X_train, X_test, y_train, y_test):

    print("\nRunning XGBoost ...")

    model = XGBRegressor(
        random_state=42,
        objective="reg:squarederror"
    )

    params = {
        "n_estimators": [100, 150],
        "max_depth": [5, 8],
        "learning_rate": [0.05, 0.1]
    }

    grid = GridSearchCV(
        estimator=model,
        param_grid=params,
        cv=3,
        scoring="r2",
        n_jobs=-1
    )

    # Training
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    print("Best Params:", grid.best_params_)

    # Prediction
    pred = best_model.predict(X_test)

    # Evaluation
    result = evaluate_model("XGBoost", y_test, pred)

    # Save
    joblib.dump(best_model, "xgboost.pkl")

    return result


# ============================================================
# 8. Compare Models
# ============================================================
def compare_models(results):

    df_results = pd.DataFrame(results)

    df_results = df_results.sort_values(
        by="R2 Score",
        ascending=False
    )

    print("\n" + "=" * 60)
    print("Final Comparison")
    print("=" * 60)
    print(df_results)

    df_results.to_csv("model_results.csv", index=False)

    best_model = df_results.iloc[0]["Model"]

    print("\nBest Model =", best_model)

"""
# ============================================================
# 9. Main
# ============================================================
def main():

    # Load
    df = load_data(DATA_PATH)

    # Prepare
    X, y = prepare_features(df)

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # =============================
    # Model 1
    # =============================
    result_lr = run_linear_regression(
        X_train, X_test, y_train, y_test
    )

    # بعده اعمل commit:
    # git add .
    # git commit -m "Finished Linear Regression"
    # git push
"""
    # =============================
    # Model 2
    # =============================
    result_rf = run_random_forest(
        X_train, X_test, y_train, y_test
    )

    # بعده اعمل commit:
    # git add .
    # git commit -m "Finished Random Forest"
    # git push

    # =============================
    # Model 3
    # =============================
    result_xgb = run_xgboost(
        X_train, X_test, y_train, y_test
    )

    # بعده اعمل commit:
    # git add .
    # git commit -m "Finished XGBoost"
    # git push

    # Compare
    compare_models([
        result_lr,
        result_rf,
        result_xgb
    ])"""


if __name__ == "__main__":
    main()