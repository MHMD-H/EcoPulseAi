import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from ml.model_pipeline import (FEATURE_COLUMNS, evaluate, load_data, prepare_features,
                               split_data, temporal_folds)
from ml.models import HistoricalBaseline, build_pipeline, make_regressor, predict_values
from ml.raw_data import clean_data, create_features
from ml.predict import load_selected_model, predict
from ml.anomaly_detection import ANOMALY_FEATURES, detect_anomalies, fit_anomaly_detector
from app import app

ROOT = Path(__file__).resolve().parents[1]


def sample():
    return pd.read_json(ROOT / "data/samples/sample_real.json").iloc[:40].copy()


def test_temporal_split_and_folds_keep_equal_timestamps_together():
    frame = pd.DataFrame({"timestamp": pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-02"] * 7)})
    train, test = split_data(frame)
    assert len(train) == 3 and len(test) == 7
    assert train.timestamp.max() < test.timestamp.min()
    dates = pd.date_range("2020-01-01", periods=12).repeat(2)
    frame = pd.DataFrame({"timestamp": dates})
    for tr, val in temporal_folds(frame):
        assert frame.iloc[tr].timestamp.max() < frame.iloc[val].timestamp.min()


def test_cleaning_keeps_zeros_spikes_and_missing_observations():
    frame = sample().iloc[:27].copy()
    frame["meter_reading"] = [0.] * 26 + [999999.]
    frame.loc[frame.index[0], "air_temperature"] = np.nan
    result = clean_data(frame)
    assert len(result) == 27
    assert result.meter_reading.tolist() == [0.] * 26 + [999999.]
    first = result.iloc[0]
    assert pd.isna(first.air_temperature) and first.air_temperature_missing == 1
    changed = frame.copy()
    changed.loc[changed.index[-1], "air_temperature"] = -999
    pd.testing.assert_series_equal(clean_data(changed).iloc[0], first)


def test_training_serving_have_identical_time_aware_features():
    frame = sample().iloc[[0, 1, 3, 4]].copy()
    frame["meter_reading"] = [10., 20., 30., 40.]
    other = frame.copy()
    other["meter"] = 1
    other["meter_reading"] += 1000
    frame = pd.concat([frame, other], ignore_index=True)
    frame.loc[0, ["air_temperature", "air_temperature_missing"]] = [33., 1]
    trained = prepare_features(frame)
    served = create_features(frame).sort_values("timestamp").reset_index(drop=True)
    pd.testing.assert_frame_equal(trained[FEATURE_COLUMNS], served[FEATURE_COLUMNS])
    meter = served[served.meter == 0].sort_values("timestamp")
    assert meter.lag_1.tolist() == [0, 10, 0, 30]
    assert meter.lag_1_available.tolist() == [0, 1, 0, 1]
    assert meter.rolling_mean_24.iloc[2] == 15
    assert pd.isna(meter.air_temperature.iloc[0])
    assert pd.isna(meter.temp_x_occupancy.iloc[0])
    changed = frame.copy()
    changed.loc[2, "meter_reading"] = 999999
    expected = prepare_features(changed)
    np.testing.assert_allclose(expected.loc[expected.timestamp <= meter.timestamp.iloc[2], "lag_1"],
                               served.loc[served.timestamp <= meter.timestamp.iloc[2], "lag_1"])


def test_target_transform_and_training_imputation_remain_in_original_units():
    X = pd.DataFrame({"numeric": [2., np.nan, 8.], "category": ["A", "A", "B"]})
    y = pd.Series([9., 9., 9.])
    estimator = build_pipeline(DummyRegressor(), X).fit(X, y)
    output = predict_values(estimator, pd.DataFrame({"numeric": [999., np.nan], "category": ["unseen", "A"]}))
    np.testing.assert_allclose(output, [9., 9.])
    assert estimator.regressor_.named_steps["prep"].named_transformers_["num"].named_steps["impute"].statistics_[0] == 5


def test_baseline_fallback_and_factory_learning_rate():
    X = pd.DataFrame({"meter": [0, 1], "lag_1": [0., 0.], "lag_1_available": [0, 0]})
    model = HistoricalBaseline(1).fit(X, pd.Series([10., 30.]))
    future = pd.DataFrame({"meter": [0, 1, 9], "lag_1": [0., 0., 0.], "lag_1_available": [1, 0, 0]})
    np.testing.assert_array_equal(model.predict(future), [0., 30., 20.])
    boosted = make_regressor("XGBoost", {"learning_rate": .123, "n_estimators": 2})
    assert boosted.get_params()["learning_rate"] == .123


def test_metrics_and_manifest_reject_tampered_artifact(tmp_path):
    result = evaluate("test", [0, 10], [0, 8])
    assert result["MAE"] == 1 and result["WAPE"] == 20
    assert evaluate("test", [0, 0], [0, 1])["WAPE"] is None
    X = pd.DataFrame({"meter": [0, 1]})
    estimator = HistoricalBaseline().fit(X, pd.Series([10., 20.]))
    artifact = tmp_path / "best_model.pkl"
    joblib.dump(estimator, artifact)
    manifest = {"artifact": artifact.name,
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "features": ["meter"]}
    (tmp_path / "selection.json").write_text(json.dumps(manifest), encoding="utf8")
    assert load_selected_model(tmp_path).predict(X).tolist() == [10, 20]
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    joblib.dump(estimator, legacy / "best_model.pkl")
    selection = tmp_path / "selection.json"
    selection.unlink()
    with pytest.raises(FileNotFoundError, match="selection"):
        load_selected_model(tmp_path)
    selection.write_text(json.dumps(manifest), encoding="utf8")
    artifact.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="hash"):
        load_selected_model(tmp_path)


def test_anomaly_model_has_explicit_schema_and_batch_stable_scores():
    frame = sample()
    model = fit_anomaly_detector(frame)
    assert list(model.feature_names_in_) == ANOMALY_FEATURES
    result = detect_anomalies(frame)
    singleton = detect_anomalies(frame.iloc[[5]])
    assert singleton.anomaly_flag.iloc[0] == result.anomaly_flag.iloc[5]
    assert singleton.anomaly_score.iloc[0] == pytest.approx(result.anomaly_score.iloc[5])
    assert result.anomaly_score.between(0, 1).all()


def test_selected_artifacts_and_api_preserve_phase_one_behavior():
    manifest = json.loads((ROOT / "models/selection.json").read_text(encoding="utf8"))
    assert manifest["artifact_sha256"] == hashlib.sha256((ROOT / "models/best_model.pkl").read_bytes()).hexdigest()
    validation = [row for row in manifest["metrics"] if row["split"] == "validation"]
    assert manifest["selected"] == min(validation, key=lambda row: row["MAE"])["model"]
    assert manifest["periods"]["train"]["end"] < manifest["periods"]["validation"]["start"]
    assert manifest["periods"]["validation"]["end"] < manifest["periods"]["test"]["start"]
    client = TestClient(app)
    response = client.get("/run")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 5455
    assert all(row["prediction"] is not None and row["anomaly_flag"] is not None for row in rows)
    assert rows[0]["meter_reading"] == rows[0]["CO2"] == 0
    frame = sample().iloc[:3].copy()
    expected = predict(frame.copy()).prediction.iloc[1]
    frame.loc[frame.index[1:], "meter_reading"] = 99999
    assert predict(frame).prediction.iloc[1] == pytest.approx(expected)

def test_recursive_day_does_not_observe_future_targets():
    from ml.model_pipeline import forecast_day
    frame = sample()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    origin = frame.timestamp.iloc[10]
    train = prepare_features(frame[frame.timestamp < origin])
    estimator = HistoricalBaseline(1).fit(train[FEATURE_COLUMNS], train["meter_reading"])
    first = forecast_day(estimator, frame, origin)
    changed = frame.copy()
    changed.loc[changed.timestamp >= origin, "meter_reading"] = 999999
    second = forecast_day(estimator, changed, origin)
    assert len(first) > 1 and first["step"].between(1, 24).all()
    np.testing.assert_allclose(first.prediction, second.prediction)
    assert (second.meter_reading == 999999).all()

def test_demo_preparation_keeps_identity_and_historical_values():
    from ml.prepare_sample import prepare_samples
    frame = sample()
    other = frame.copy()
    other["meter"] = 1
    small, demo = prepare_samples(pd.concat([other, frame.iloc[::-1]], ignore_index=True))
    assert len(demo) == len(frame) == len(small)
    assert demo.building_id.eq(32).all() and demo.meter.eq(0).all()
    assert demo.timestamp.is_monotonic_increasing
    assert demo.meter_reading.tolist() == frame.meter_reading.tolist()

def test_deployment_bundle_has_verified_runtime_assets():
    config = json.loads((ROOT / "vercel.json").read_text(encoding="utf8"))
    include = config["functions"]["api/index.py"]["includeFiles"].strip("{}").split(",")
    for path in ["models/best_model.pkl", "models/selection.json", "models/anomaly_model.pkl",
                 "models/anomaly_selection.json", "data/carbonwise.db"]:
        assert path in include and (ROOT / path).is_file()
    assert not any("legacy" in path for path in include)
    assert "data/samples/sample_real.json" not in include
    manifest = json.loads((ROOT / "models/anomaly_selection.json").read_text(encoding="utf8"))
    assert manifest["artifact_sha256"] == hashlib.sha256((ROOT / "models/anomaly_model.pkl").read_bytes()).hexdigest()
    assert manifest["features"] == ANOMALY_FEATURES
    assert int(manifest["train_buildings"]) > 1

@pytest.mark.parametrize("name", ["Random Forest", "XGBoost", "CatBoost"])
def test_optional_tuning_uses_factory_parameter_names(name):
    from ml.model_pipeline import tune_parameters
    data = prepare_features(sample())
    params = tune_parameters(name, data, trials=1)
    assert "lr" not in params
    estimator = make_regressor(name, params)
    for key, value in params.items():
        assert estimator.get_params()[key] == value
