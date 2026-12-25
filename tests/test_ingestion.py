import pytest
from fastapi.testclient import TestClient
from app import app

client=TestClient(app)

READINGS = """Building Number,Energy Consumption,Date and Time,Meter Type
A,0,2020-01-01T00:00:00Z,electricity
A,10,2020-01-01T01:00:00Z,electricity
B,5,2020-01-01T00:00:00Z,electricity
"""
BUILDINGS = """building_id,primary_use,square_feet,building_age
A,Office,100,5
B,Office,200,6
"""

def payload(**updates):
    return dict({"readings_csv":READINGS,"buildings_csv":BUILDINGS}, **updates)

def test_preview_accepts_aliases_and_requires_no_write(tmp_path,monkeypatch):
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(tmp_path/"customers"))
    response=client.post("/api/ingestion/preview",json=payload())
    assert response.status_code==200
    data=response.json()
    assert data["valid"] and data["record_count"]==3 and data["building_count"]==2
    assert data["mappings"]["readings"]["Energy Consumption"]=="meter_reading"
    assert data["warnings"]
    assert not (tmp_path/"customers").exists()

@pytest.mark.parametrize("changes", [
    {"readings_csv":READINGS.replace("A,10","A,-10")},
    {"readings_csv":READINGS.replace("2020-01-01T01:00:00Z","2020-01-01T00:00:00Z")},
    {"buildings_csv":BUILDINGS.replace("A,Office,100,5","A,Office,,5")},
    {"readings_csv":READINGS.replace("A,10","<script>,10")},
    {"readings_csv":READINGS.replace("A,10,","A,10,extra,")},
])
def test_invalid_preview_and_commit_never_write(tmp_path,monkeypatch,changes):
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(tmp_path/"customers"))
    preview=client.post("/api/ingestion/preview",json=payload(**changes)).json()
    assert not preview["valid"] and preview["errors"]
    assert client.post("/api/ingestion/commit",json=payload(**changes)).status_code==422
    assert not (tmp_path/"customers").exists()


def test_manual_mapping_and_weather_context():
    from backend.schemas.customer_ingestion import CsvUpload
    from backend.services.ingestion_service import prepare_upload
    readings=READINGS.replace("Energy Consumption","customer_col")
    weather="""building_id,timestamp,air_temperature
A,2019-12-31T19:00:00-05:00,20
"""
    upload=CsvUpload(**payload(readings_csv=readings,weather_csv=weather,
                               mappings={"readings":{"customer_col":"meter_reading"}}))
    preview,rows=prepare_upload(upload)
    assert preview.valid and rows[0].meter_reading==0 and rows[0].air_temperature==20
    assert rows[0].air_temperature_missing==0 and rows[1].air_temperature_missing==1
    assert rows[0].dew_temperature is None and rows[0].dew_temperature_missing==1
    assert rows[0].timestamp.isoformat()=="2020-01-01T00:00:00+00:00"


def test_live_commit_keeps_demo_and_other_customers_isolated(tmp_path,monkeypatch):
    import hashlib
    from pathlib import Path
    from backend.database.connection import DEFAULT_DB
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(tmp_path/"customers"))
    before=hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest()
    response=client.post("/api/ingestion/commit",json=payload())
    assert response.status_code==200,response.text[:500]
    receipt=response.json()
    assert receipt["record_count"]==3
    header={"X-CarbonWise-Dataset":receipt["dataset_token"]}
    uploaded=client.get("/run",headers=header)
    assert uploaded.status_code==200
    rows=uploaded.json()
    assert len(rows)==3 and {r["building_id"] for r in rows}=={"A","B"}
    assert rows[0]["meter_reading"]==rows[0]["CO2"]==0
    assert all(r["prediction"] is not None and r["anomaly_flag"] is not None for r in rows)
    assert len(client.get("/run").json())==5455
    assert len(client.get("/api/series",params={"building_id":"A"},headers=header).json())==2
    assert client.get("/run",headers={"X-CarbonWise-Dataset":"a"*64}).status_code==503
    second=client.post("/api/ingestion/commit",json=payload(
        readings_csv=READINGS.replace("A,10","A,99")))
    assert second.status_code==200,second.text[:500]
    assert second.json()["dataset_token"]!=receipt["dataset_token"]
    assert client.get("/run",headers=header).json()==rows
    assert hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest()==before


def test_failed_model_does_not_publish_database(tmp_path,monkeypatch):
    from unittest.mock import patch
    root=tmp_path/"customers"
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(root))
    with patch("backend.services.analysis_service.predict",side_effect=RuntimeError("model failure")):
        result=client.post("/api/ingestion/commit",json=payload())
    assert result.status_code==503
    assert not root.exists() or not list(root.iterdir())
    assert len(client.get("/run").json())==5455


def test_hosted_upload_requires_persistent_storage(tmp_path,monkeypatch):
    monkeypatch.setenv("VERCEL","1")
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(tmp_path/"customers"))
    result=client.post("/api/ingestion/commit",json=payload())
    assert result.status_code==503
    assert not (tmp_path/"customers").exists()

def test_internal_pretrained_publication(tmp_path,monkeypatch):
    from backend.schemas.customer_ingestion import CsvUpload
    from backend.services.ingestion_service import commit_upload
    from backend.services.analysis_service import get_analysis_service
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(tmp_path/"customers"))
    receipt=commit_upload(CsvUpload(**payload()),get_analysis_service())
    assert receipt.record_count==3

def test_preview_preserves_missing_actual_and_rejects_conflicting_context():
    from backend.schemas.customer_ingestion import CsvUpload
    from backend.services.ingestion_service import prepare_upload
    preview,rows=prepare_upload(CsvUpload(**payload(readings_csv=READINGS.replace("A,10,","A,,"))))
    assert preview.valid and rows[0].meter_reading==0 and rows[1].meter_reading is None
    conflict=BUILDINGS.replace("B,Office,200,6","A,Office,200,6")
    assert not prepare_upload(CsvUpload(**payload(buildings_csv=conflict)))[0].valid
    duplicated=READINGS.replace("Energy Consumption","Building Number")
    assert not prepare_upload(CsvUpload(**payload(readings_csv=duplicated)))[0].valid


def test_customer_header_cors_and_invalid_capability(tmp_path,monkeypatch):
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(tmp_path/"customers"))
    preflight=client.options("/run",headers={"Origin":"http://localhost:8080",
        "Access-Control-Request-Method":"GET","Access-Control-Request-Headers":"X-CarbonWise-Dataset"})
    assert preflight.status_code==200
    assert "x-carbonwise-dataset" in preflight.headers["access-control-allow-headers"].lower()
    assert client.get("/run",headers={"X-CarbonWise-Dataset":"../carbonwise.db"}).status_code==503
    assert not (tmp_path/"customers").exists()


def test_actual_post_prediction_uses_trained_artifacts_and_missing_weather_flags(tmp_path,monkeypatch):
    from sqlalchemy import create_engine, text
    monkeypatch.setenv("CARBONWISE_CUSTOMER_DB_DIR",str(tmp_path/"customers"))
    response=client.post("/api/ingestion/commit",json=payload(readings_csv=READINGS.replace("A,10,","A,,")))
    assert response.status_code==200,response.text
    token=response.json()["dataset_token"]
    data=client.get("/run",headers={"X-CarbonWise-Dataset":token}).json()
    missing=[row for row in data if row["meter_reading"] is None]
    assert len(missing)==1 and missing[0]["prediction"] is not None
    assert missing[0]["CO2"] is None and missing[0]["anomaly_flag"] is None
    engine=create_engine("sqlite:///"+str(tmp_path/"customers"/(token+".db")))
    with engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM readings WHERE air_temperature IS NULL AND air_temperature_missing=1")).scalar()==3
    engine.dispose()
