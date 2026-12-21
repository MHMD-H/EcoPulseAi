"""Shared regression strategies and prediction contract."""
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
MODEL_CONFIGS = {
    "Random Forest": {"n_estimators": 64, "max_depth": 14, "max_features": 0.6},
    "XGBoost": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.08},
    "CatBoost": {"iterations": 200, "depth": 6, "learning_rate": 0.08},
}
BASELINES = {"Mean": None, "Previous Reading": 1, "Previous Day": 24, "Previous Week": 168}


class HistoricalBaseline(RegressorMixin, BaseEstimator):
    """A baseline with a training-only per-meter mean when history is unavailable."""

    def __init__(self, lag=None):
        self.lag = lag

    def fit(self, X, y):
        self.feature_names_in_ = np.asarray(X.columns)
        self.n_features_in_ = len(X.columns)
        self.mean_ = float(np.mean(y))
        self.meter_means_ = pd.Series(np.asarray(y), index=X.index).groupby(X["meter"]).mean().to_dict()
        return self

    def predict(self, X):
        fallback = X["meter"].map(self.meter_means_).fillna(self.mean_)
        if self.lag is None:
            return fallback.to_numpy()
        return X[f"lag_{self.lag}"].where(X[f"lag_{self.lag}_available"].eq(1), fallback).to_numpy()


def make_regressor(name, params):
    if name == "Random Forest":
        return RandomForestRegressor(**params, random_state=SEED, n_jobs=6)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(**params, objective="reg:squarederror", random_state=SEED, n_jobs=6, tree_method="hist")
    if name == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**params, random_seed=SEED, verbose=False, thread_count=6, allow_writing_files=False)
    raise ValueError(f"Unknown regression strategy: {name}")


def build_pipeline(model, X):
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def predict_values(model, X):
    values = model.predict(X)
    # The preserved pre-Phase-2 pipelines were fitted on log1p(target).
    if not isinstance(model, (TransformedTargetRegressor, HistoricalBaseline)):
        values = np.expm1(values)
    return np.maximum(values, 0)
