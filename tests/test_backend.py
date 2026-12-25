import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def reading(**updates):
    row = json.loads((ROOT / "data/samples/sample_real.json").read_text(encoding="utf8"))[0]
    row.update(updates)
    return row


@pytest.mark.parametrize("overrides", [
    {"building_id": " "}, {"meter": True}, {"square_feet": -1},
    {"occupancy_rate": 1.5}, {"air_temperature": "invalid"},
])
def test_invalid_metadata_returns_422(overrides):
    result = client.post("/run", json=[reading(**overrides)])
    assert result.status_code == 422


def test_openapi_lists_typed_request_and_response():
    operation = client.get("/openapi.json").json()["paths"]["/run"]["post"]
    schema = operation["requestBody"]["content"]["application/json"]["schema"]
    assert schema["maxItems"] == 10000
    assert "$ref" in schema["items"]
    response = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert "$ref" in response["items"]


def test_batch_and_byte_limits():
    row = {"building_id": "32", "meter": 0, "timestamp": "2016-01-01"}
    response = client.post("/run", json=[row] * 10001)
    assert response.status_code == 422
    response = client.post("/run", content=b" " * (8 * 1024 * 1024 + 1),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 413


def test_cors_does_not_allow_unconfigured_external_origin():
    response = client.options("/run", headers={
        "Origin": "https://unexpected.example", "Access-Control-Request-Method": "POST"
    })
    assert "access-control-allow-origin" not in response.headers
    response = client.options("/run", headers={
        "Origin": "http://localhost:8080", "Access-Control-Request-Method": "POST"
    })
    assert response.headers.get("access-control-allow-origin") == "http://localhost:8080"


def test_existing_contract_preserves_zero_and_forecast_only_reading():
    response = client.post("/run", json=[reading(meter_reading=0)])
    assert response.status_code == 200
    row = response.json()[0]
    assert row["meter_reading"] == row["CO2"] == 0
    source = reading()
    source.pop("meter_reading")
    result = client.post("/run", json=[source]).json()[0]
    assert result["meter_reading"] is None and result["prediction"] is not None
    assert result["anomaly_flag"] is None and result["CO2"] is None

def test_duplicate_canonical_utc_identity_and_streamed_request():
    a = reading(timestamp="2016-01-01T00:00:00Z", meter=0)
    b = reading(timestamp="2015-12-31T19:00:00-05:00", meter="0")
    assert client.post("/run", json=[a, b]).status_code == 422
    chunks = iter([b" " * (4 * 1024 * 1024), b" " * (4 * 1024 * 1024 + 1)])
    response = client.post("/run", content=chunks, headers={"Content-Type": "application/json"})
    assert response.status_code == 413


def test_reordered_carbon_results_keep_meter_identity():
    from backend.services.carbon_service import carbon_pipeline
    def reordered(df):
        result, buildings, daily = carbon_pipeline(df)
        return result.iloc[::-1].reset_index(drop=True), buildings, daily

    rows = [reading(meter=0, meter_reading=100), reading(meter=1, meter_reading=20)]
    with patch("backend.services.analysis_service.carbon_pipeline", side_effect=reordered):
        response = client.post("/run", json=rows)
    assert response.status_code == 200
    assert [(r["meter"], r["CO2"]) for r in response.json()] == [(0, 40), (1, 5)]


def test_stage_output_with_missing_key_is_unavailable_for_entire_stage():
    from ml.predict import predict
    rows = [reading(meter=0), reading(meter=1)]
    with patch("backend.services.analysis_service.predict", side_effect=lambda df: predict(df).iloc[:1]):
        response = client.post("/run", json=rows)
    assert response.status_code == 200
    assert all(r["prediction"] is None for r in response.json())
    assert all(r["CO2"] is not None for r in response.json())


def test_untrusted_output_fields_are_ignored():
    response = client.post("/run", json=[reading(meter_reading=0, prediction=99999, CO2=99999, anomaly_flag=1)])
    assert response.status_code == 200
    result = response.json()[0]
    assert result["prediction"] != 99999 and result["CO2"] == 0

def test_carbon_totals_do_not_require_intensity_metadata():
    import pandas as pd
    from backend.services.carbon_service import carbon_pipeline
    frame = pd.DataFrame([{"timestamp": "2016-01-01", "building_id": "32", "meter": 0,
                           "meter_reading": 100, "prediction": 80}])
    result, buildings, daily = carbon_pipeline(frame)
    assert result.CO2.iloc[0] == 40 and result.forecast_CO2.iloc[0] == 32
    assert pd.isna(result.CO2_per_sqft.iloc[0])
    assert buildings.total_CO2.iloc[0] == daily.daily_CO2.iloc[0] == 40


def publish_fixture(path, rows, name, service):
    import hashlib
    from sqlalchemy.orm import Session
    from backend.database.connection import create_database_engine
    from backend.database.models import Base
    from backend.database.build_demo import publish_source
    from backend.repositories.data_source_repository import DataSourceRepository
    from backend.repositories.reading_repository import ReadingRepository
    from backend.schemas.reading_analysis import READING_BATCH_ADAPTER
    engine = create_database_engine(path)
    Base.metadata.create_all(engine)
    try:
        with Session(engine) as session, session.begin():
            content = json.dumps(rows).encode()
            source = DataSourceRepository(session).register_source(name, hashlib.sha256(content).hexdigest())
            ReadingRepository(session).add_readings(source.id, READING_BATCH_ADAPTER.validate_json(content))
            publish_source(session, source.id, "a"*64, "b"*64, service)
    finally:
        engine.dispose()


def test_demo_database_can_be_selected_and_missing_file_is_503(tmp_path, monkeypatch):
    from backend.services.analysis_service import AnalysisService
    from backend.services.carbon_service import carbon_pipeline
    path = tmp_path / "demo.db"
    service = AnalysisService(lambda frame: frame.assign(prediction=10),
        lambda frame: frame.assign(anomaly_flag=0, anomaly_score=.1, severity="Normal"), carbon_pipeline)
    publish_fixture(path, [reading(meter_reading=100)], "demo.json", service)
    monkeypatch.setenv("CARBONWISE_DB_PATH", str(path))
    result = client.get("/run")
    assert result.status_code == 200
    assert len(result.json()) == 1 and result.json()[0]["meter_reading"] == 100
    path.unlink()
    result = client.get("/run")
    assert result.status_code == 503
    assert str(tmp_path) not in result.text


@pytest.fixture
def controlled_backend(tmp_path, monkeypatch):
    from backend.services.analysis_service import AnalysisService, get_analysis_service
    from backend.services.carbon_service import carbon_pipeline

    data = [
        reading(building_id="A", timestamp="2016-01-01T23:00:00Z", meter_reading=10),
        reading(building_id="A", timestamp="2016-01-02T00:00:00Z", meter_reading=0),
        reading(building_id="A", timestamp="2016-01-02T23:00:00Z", meter_reading=20),
        reading(building_id="A", timestamp="2016-01-03T00:00:00Z", meter_reading=999),
        reading(building_id="B", timestamp="2016-01-02T12:00:00Z", meter_reading=99),
    ]
    sample = tmp_path / "controlled.db"
    calls = {"prediction": 0, "anomaly": 0, "carbon": 0}

    def predictor(frame):
        calls["prediction"] += 1
        frame = frame.sort_values("timestamp")
        frame["prediction"] = frame.groupby(["building_id", "meter"])["meter_reading"].shift(1).fillna(0)
        return frame

    def anomalies(frame):
        calls["anomaly"] += 1
        frame["anomaly_flag"] = (frame["meter_reading"] > 10).astype(int)
        frame["anomaly_score"] = frame["anomaly_flag"] * .8
        frame["severity"] = frame["anomaly_flag"].map({0:"Normal",1:"High"})
        return frame

    def carbon(frame):
        calls["carbon"] += 1
        return carbon_pipeline(frame)

    publish_fixture(sample, data, "controlled.json", AnalysisService(predictor, anomalies, carbon))
    calls.update(prediction=0, anomaly=0, carbon=0)
    monkeypatch.setenv("CARBONWISE_DB_PATH", str(sample))
    app.dependency_overrides[get_analysis_service] = lambda: AnalysisService(predictor, anomalies, carbon)
    try:
        yield calls
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)


def test_dedicated_routes_apply_filters_after_prediction(controlled_backend):
    params = {"building_id": "A", "meter": 0, "start": "2016-01-02", "end": "2016-01-03"}
    response = client.get("/api/series", params=params)
    assert response.status_code == 200
    rows = response.json()
    assert [x["meter_reading"] for x in rows] == [0, 20]
    assert [x["prediction"] for x in rows] == [10, 0]
    assert client.get("/api/anomalies", params=params).json() == [rows[1]]
    response = client.get("/api/summary", params=params)
    assert response.status_code == 200
    summary = response.json()
    assert summary["source"] == "controlled.json"
    group = summary["groups"][0]
    assert group["record_count"] == 2 and group["observed_hours"] == 2
    assert group["expected_hours"] == 24
    assert group["coverage_pct"] == pytest.approx(100*2/24)
    assert group["total_actual_reading"] == 20
    assert group["total_CO2"] == 8
    assert group["total_forecast_reading"] == 10
    assert group["anomaly_count"] == 1
    assert controlled_backend == {"prediction":0,"anomaly":0,"carbon":0}


def test_forecast_route_uses_history_without_running_other_stages(controlled_backend):
    history = reading(timestamp="2016-01-01T00:00:00Z", meter_reading=17)
    target = reading(timestamp="2016-01-01T01:00:00Z")
    target.pop("meter_reading")
    response = client.post("/api/forecast", json=[history, target])
    assert response.status_code == 200
    assert response.json()[-1]["prediction"] == 17
    assert set(response.json()[-1]) == {"timestamp","building_id","meter","prediction"}
    assert controlled_backend == {"prediction":1,"anomaly":0,"carbon":0}


def test_invalid_period_and_empty_selection(controlled_backend):
    assert client.get("/api/series", params={"start":"2016-01-03","end":"2016-01-02"}).status_code == 422
    assert client.get("/api/series", params={"building_id":"missing"}).json() == []
    assert client.get("/api/summary", params={"building_id":"missing"}).json()["groups"] == []

def test_summary_separates_meters_and_preserves_unavailable_totals():
    from backend.services.analytics_service import summarize_results
    from backend.schemas.reading_analysis import AnalysisResult, ReadingFilter
    rows = [
        AnalysisResult(timestamp="2016-01-02T00:00:00Z", building_id="A", meter=0,
                       prediction=15, forecast_CO2=6),
        AnalysisResult(timestamp="2016-01-02T00:00:00Z", building_id="A", meter=1,
                       meter_reading=0, prediction=0, CO2=0, forecast_CO2=0, anomaly_flag=0),
    ]
    selection = ReadingFilter(start="2016-01-02", end="2016-01-03")
    summary = summarize_results(rows, selection, "fixture")
    missing, zero = summary.groups
    assert missing.total_actual_reading is None and missing.total_CO2 is None
    assert missing.anomaly_evaluated_count == 0 and missing.anomaly_count is None
    assert zero.anomaly_count == 0
    assert missing.coverage_pct == 0 and missing.total_forecast_reading == 15
    assert zero.total_actual_reading == zero.total_CO2 == 0
    assert zero.coverage_pct == pytest.approx(100 / 24)
    assert missing.meter == 0 and zero.meter == 1


def test_invalid_payload_does_not_echo_untrusted_input(caplog):
    response = client.post("/run", json=[reading(air_temperature="PRIVATE_INPUT_SENTINEL")])
    assert response.status_code == 422
    assert "PRIVATE_INPUT_SENTINEL" not in response.text
    assert "Rejected" in caplog.text and "1" in caplog.text
    assert "float_parsing" in caplog.text


def test_configured_cors_allows_only_exact_origin(monkeypatch):
    from backend.main import create_app
    monkeypatch.setenv("CARBONWISE_ALLOWED_ORIGINS", "https://portfolio.example, *")
    configured = TestClient(create_app())
    for origin, permitted in [("https://portfolio.example", True),
                              ("https://portfolio.example.evil", False),
                              ("http://127.0.0.1:8080", True),
                              ("http://localhost.evil:8080", False)]:
        response = configured.options("/run", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST"
        })
        assert (response.headers.get("access-control-allow-origin") == origin) == permitted


def test_unexpected_failure_response_is_safe(caplog):
    from backend.services.analysis_service import get_analysis_service
    class BrokenService:
        def analyze(self, data):
            raise RuntimeError("PRIVATE_INTERNAL_SENTINEL")
    app.dependency_overrides[get_analysis_service] = lambda: BrokenService()
    try:
        response = TestClient(app, raise_server_exceptions=False).post("/run", json=[reading()])
        assert response.status_code == 500
        assert response.json() == {"detail": "Analysis failed"}
        assert "PRIVATE_INTERNAL_SENTINEL" in caplog.text
    finally:
        app.dependency_overrides.pop(get_analysis_service, None)


def test_vercel_routes_include_new_api_before_static_fallback():
    config = json.loads((ROOT / "vercel.json").read_text(encoding="utf8"))
    routes = config["routes"]
    assert routes[1] == {"src": "/api/(series|anomalies|summary|forecast)", "dest": "/api/index.py"}
    from api.index import app as vercel_app
    assert vercel_app is app

def test_negative_stage_value_is_unavailable_not_negative_consumption():
    def broken_prediction(frame):
        return frame.assign(prediction=-10)
    with patch("backend.services.analysis_service.predict", side_effect=broken_prediction):
        result = client.post("/run", json=[reading(meter_reading=100)])
    assert result.status_code == 200
    assert result.json()[0]["prediction"] is None
    assert result.json()[0]["CO2"] == 40


def test_numeric_building_ids_share_one_identity():
    a = reading(building_id=32)
    b = reading(building_id=32.0)
    assert client.post("/run", json=[a,b]).status_code == 422


def test_actual_sample_summary_matches_stored_readings():
    rows = json.loads((ROOT / "data/samples/sample_real.json").read_text(encoding="utf8"))
    response = client.get("/api/summary")
    assert response.status_code == 200
    group = response.json()["groups"][0]
    assert group["record_count"] == group["observed_count"] == len(rows) == 5455
    assert group["expected_hours"] == 8784
    assert group["observed_hours"] == 5455
    assert group["coverage_pct"] == pytest.approx(100*5455/8784)
    assert group["total_actual_reading"] == pytest.approx(sum(r["meter_reading"] for r in rows))
    assert group["total_CO2"] == pytest.approx(group["total_actual_reading"] * .4)


def test_startup_does_not_import_forecasting_artifact():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-B", "-c",
                             "import sys; from backend.main import app; assert 'ml.predict' not in sys.modules"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_validation_response_is_bounded(caplog):
    rows = [reading(meter=-1) for _ in range(30)]
    response = client.post("/run", json=rows)
    assert response.status_code == 422 and response.json()["error_count"] == 30
    assert len(response.json()["detail"]) == 20
    assert "30 reading(s)" in caplog.text
