"""Chronological training, strategy selection and retrospective evaluation."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from ml.models import (BASELINES, MODEL_CONFIGS, SEED, HistoricalBaseline,
                       build_pipeline, make_regressor, predict_values)
from ml.raw_data import create_features

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "DataDetox100%.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "phase2"
FEATURE_COLUMNS = [
    "meter", "primary_use", "square_feet", "air_temperature", "cloud_coverage",
    "dew_temperature", "precip_depth_1_hr", "sea_level_pressure", "wind_direction",
    "wind_speed", "building_age", "air_temperature_missing", "dew_temperature_missing",
    "sea_level_pressure_missing", "wind_speed_missing", "wind_direction_missing",
    "cloud_coverage_missing", "hour", "day_of_week", "month", "is_weekend",
    "is_working_hour", "occupancy_rate", "lag_1", "lag_24", "lag_168",
    "rolling_mean_24", "rolling_std_24", "hour_sin", "hour_cos", "day_sin",
    "day_cos", "month_sin", "month_cos", "temp_x_occupancy", "sqft_x_occupancy",
    "age_x_meter", "humidity_x_temperature", "lag_1_available",
    "lag_24_available", "lag_168_available",
]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    if df.duplicated(["building_id", "meter", "timestamp"]).any():
        raise ValueError("Duplicate reading identity")
    return df.sort_values("timestamp").reset_index(drop=True)


def split_data(df, fraction=0.8):
    times = pd.Index(df["timestamp"].unique()).sort_values()
    if len(times) < 2 or not 0 < fraction < 1:
        raise ValueError("At least two unique timestamps and a valid fraction are required")
    boundary = times[min(max(int(len(times) * fraction), 1), len(times) - 1)]
    return df[df["timestamp"] < boundary].copy(), df[df["timestamp"] >= boundary].copy()


def temporal_folds(df, n_splits=3):
    times = pd.Index(df["timestamp"].unique()).sort_values()
    for train, validation in TimeSeriesSplit(n_splits=n_splits).split(times):
        yield (np.flatnonzero(df["timestamp"].isin(times[train])),
               np.flatnonzero(df["timestamp"].isin(times[validation])))


def prepare_features(df):
    # The serving transformation restores missing weather before building interactions.
    return create_features(df).sort_values("timestamp").reset_index(drop=True)


def evaluate(name, y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    denominator = np.abs(y).sum()
    return {"model": name, "rows": len(y), "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred)) if len(y) > 1 else None,
            "WAPE": float(100 * np.abs(y - pred).sum() / denominator) if denominator else None}


def tune_parameters(name, train, trials):
    params = MODEL_CONFIGS[name].copy()
    if not trials:
        return params
    import optuna

    X = train[FEATURE_COLUMNS]
    y = train["meter_reading"]

    def objective(trial):
        if name == "Random Forest":
            suggested = {"n_estimators": trial.suggest_int("n_estimators", 48, 100),
                         "max_depth": trial.suggest_int("max_depth", 10, 18)}
        elif name == "XGBoost":
            suggested = {"n_estimators": trial.suggest_int("n_estimators", 100, 300),
                         "max_depth": trial.suggest_int("max_depth", 4, 8),
                         "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15)}
        else:
            suggested = {"iterations": trial.suggest_int("iterations", 100, 300),
                         "depth": trial.suggest_int("depth", 4, 8),
                         "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15)}
        scores = []
        for tr, val in temporal_folds(train):
            y_fold = y.iloc[tr]
            if y_fold.nunique() == 1:
                # A constant chronological fold contains no target variation to learn.
                pred = np.full(len(val), y_fold.iloc[0])
            else:
                fitted = build_pipeline(make_regressor(name, params | suggested), X.iloc[tr])
                fitted.fit(X.iloc[tr], y_fold)
                pred = predict_values(fitted, X.iloc[val])
            scores.append(mean_absolute_error(y.iloc[val], pred))
        return np.mean(scores)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    return params | study.best_params


def grouped_metrics(name, test, pred):
    frame = test[["building_id", "meter", "meter_reading"]].copy()
    frame["prediction"] = pred
    for keys in [["meter"], ["building_id", "meter"]]:
        for group, rows in frame.groupby(keys):
            values = group if isinstance(group, tuple) else (group,)
            yield {"group": "+".join(keys), **dict(zip(keys, values)),
                   **evaluate(name, rows["meter_reading"], rows["prediction"])}


def forecast_day(estimator, data, origin):
    """Recursive 24-hour replay. Future readings are hidden before the first forecast."""
    origin = pd.Timestamp(origin)
    window = data[(data.timestamp >= origin - pd.Timedelta(hours=168)) &
                  (data.timestamp < origin + pd.Timedelta(hours=24))].copy()
    targets = window.loc[window.timestamp >= origin, ["timestamp", "building_id", "meter", "meter_reading"]].copy()
    window.loc[targets.index, "meter_reading"] = np.nan
    targets["prediction"] = np.nan
    targets["step"] = ((targets.timestamp - origin).dt.total_seconds() // 3600 + 1).astype(int)
    for timestamp in sorted(targets.timestamp.unique()):
        history = create_features(window[window.timestamp <= timestamp])
        current = history[history.timestamp == timestamp]
        pred = predict_values(estimator, current[list(estimator.feature_names_in_)])
        targets.loc[current.index, "prediction"] = pred
        window.loc[current.index, "meter_reading"] = pred
    return targets.sort_values(["timestamp", "building_id", "meter"])


def evaluate_day_horizon(path=DATA_PATH, model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    manifest = json.loads((model_dir / "selection.json").read_text(encoding="utf8"))
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("Horizon data must match the trained dataset")
    data = load_data(path)
    _, test = split_data(data)
    origins = [test.timestamp.min().ceil("D"), test.timestamp.max().floor("D")]
    scores = []
    for name in [*BASELINES, *MODEL_CONFIGS]:
        filename = manifest["candidate_artifacts"][name]
        estimator = joblib.load(model_dir / filename)
        forecasts = pd.concat([forecast_day(estimator, data, origin) for origin in origins])
        for step, rows in forecasts.groupby("step"):
            scores.append({"horizon_hour": int(step), **evaluate(name, rows.meter_reading, rows.prediction)})
        scores.append({"horizon_hour": "all", **evaluate(name, forecasts.meter_reading, forecasts.prediction)})
        print(name, "24h endpoint:", scores[-2], flush=True)
    pd.DataFrame(scores).to_csv(report_dir / "horizon_24h_metrics.csv", index=False)
    (report_dir / "horizon_24h_context.json").write_text(json.dumps({
        "origins_utc": list(map(str, origins)),
        "method": "Two held-out day origins; recursive predictions replace all unavailable future targets. "
                  "Historical weather and static context at target time are supplied, an optimistic replay "
                  "rather than verified future weather forecasts."
    }, indent=2), encoding="utf8")
    return scores


def error_analysis(test, prediction, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = test.assign(error=test["meter_reading"].to_numpy() - prediction)
    for column in ["hour", "month"]:
        data.groupby(column)["error"].mean().plot(title=f"Mean signed error by {column}")
        plt.ylabel("Actual minus forecast (original units)")
        plt.tight_layout()
        plt.savefig(directory / f"error_{column}.png")
        plt.close()


def feature_importance(model, directory):
    if not hasattr(model, "regressor_"):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fitted = model.regressor_
    features = fitted.named_steps["prep"].get_feature_names_out()
    scores = fitted.named_steps["model"].feature_importances_
    pd.Series(scores, index=features).nlargest(20).sort_values().plot.barh(figsize=(9, 6))
    plt.title("Model feature importance")
    plt.tight_layout()
    plt.savefig(directory / "feature_importance.png")
    plt.close()


def main(path=DATA_PATH, trials=0, model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    path, model_dir, report_dir = Path(path), Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    raw = load_data(path)
    data = prepare_features(raw)
    train_val, test = split_data(data)
    train, validation = split_data(train_val, fraction=0.75)
    print("Rows:", len(train), len(validation), len(test), flush=True)
    X, y = train[FEATURE_COLUMNS], train["meter_reading"]
    fitted, configurations, metrics, groups = {}, {}, [], []

    for name, lag in BASELINES.items():
        fitted[name] = HistoricalBaseline(lag).fit(X, y)
        configurations[name] = {"lag": lag}
    for name in MODEL_CONFIGS:
        params = tune_parameters(name, train, trials)
        print(f"Training {name}: {params}", flush=True)
        fitted[name] = build_pipeline(make_regressor(name, params), X).fit(X, y)
        configurations[name] = params

    for name, estimator in fitted.items():
        pred = predict_values(estimator, validation[FEATURE_COLUMNS])
        metrics.append({"split": "validation", **evaluate(name, validation["meter_reading"], pred)})
    winner = min(metrics, key=lambda row: row["MAE"])["model"]
    print("Validation winner:", winner, flush=True)

    for name, estimator in fitted.items():
        pred = predict_values(estimator, test[FEATURE_COLUMNS])
        result = {"split": "test", **evaluate(name, test["meter_reading"], pred)}
        metrics.append(result)
        groups.extend(grouped_metrics(name, test, pred))
        print(result, flush=True)
        if name == winner:
            error_analysis(test, pred, report_dir)
            feature_importance(estimator, report_dir)

    # Re-evaluate the previous saved models on corrected history. Use a training-only
    # median for restored missing numeric fields because legacy pipelines have no imputer.
    legacy = model_dir / "legacy"
    for label, name in [("Random Forest", "rf.pkl"), ("XGBoost", "xgb.pkl"),
                        ("CatBoost", "cat.pkl"), ("Best model", "best_model.pkl")]:
        if not (legacy / name).is_file():
            continue
        old = joblib.load(legacy / name)
        cols = list(old.feature_names_in_)
        old_X = test[cols].copy()
        numeric = old_X.select_dtypes(include=np.number).columns
        old_X[numeric] = old_X[numeric].fillna(train[numeric].median())
        pred = predict_values(old, old_X)
        result = {"split": "legacy_test", **evaluate(label, test["meter_reading"], pred)}
        metrics.append(result)
        print(result, flush=True)

    pd.DataFrame(metrics).to_csv(report_dir / "metrics.csv", index=False)
    pd.DataFrame(groups).to_csv(report_dir / "grouped_metrics.csv", index=False)
    artifacts = {}
    for name, estimator in fitted.items():
        filename = "best_model.pkl" if name == winner else name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(estimator, model_dir / filename, compress=3)
        artifacts[name] = filename
    best = model_dir / "best_model.pkl"
    coverage = {f"{lag}h": float(test[f"lag_{lag}_available"].mean()) for lag in [1, 24, 168]}
    manifest = {
        "selected": winner, "selection_metric": "validation MAE",
        "artifact": best.name, "artifact_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
        "dataset": str(path.relative_to(BASE_DIR)) if path.is_relative_to(BASE_DIR) else path.name,
        "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "features": FEATURE_COLUMNS, "seed": SEED, "optuna_trials": trials,
        "parameters": configurations, "candidate_artifacts": artifacts, "versions": {name: importlib.metadata.version(name)
          for name in ["numpy", "pandas", "scikit-learn", "joblib", "xgboost", "catboost"]},
        "periods": {name: {"rows": len(frame), "start": str(frame.timestamp.min()),
                           "end": str(frame.timestamp.max())}
                    for name, frame in [("train", train), ("validation", validation), ("test", test)]},
        "lag_coverage": coverage, "metrics": metrics,
        "limitations": "Already-cleaned 2016 data; target clipping and dropped zero streaks cannot be reversed. "
                       "Test period overlaps the earlier review. One-hour-ahead historical replay, "
                       "with past readings available and weather/context known at target time; "
                       "no independent future dataset. Run --horizon-only separately for recursive day replay."
    }
    (model_dir / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Selection manifest written:", model_dir / "selection.json", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--horizon-only", action="store_true")
    args = parser.parse_args()
    if args.horizon_only:
        evaluate_day_horizon(args.data)
    else:
        main(args.data, args.trials)
