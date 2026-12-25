import pytest
from sqlalchemy import inspect

def test_seven_tables_and_foreign_keys(tmp_path):
    from backend.database.connection import create_database_engine
    from backend.database.models import Base
    engine = create_database_engine(tmp_path / "test.db")
    Base.metadata.create_all(engine)
    assert set(inspect(engine).get_table_names()) == {
        "buildings", "meters", "data_sources", "readings", "emission_factors",
        "analysis_runs", "analysis_results"
    }
    with engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
    engine.dispose()

def test_import_repository_idempotence_and_utc_filters(tmp_path):
    from backend.database.connection import create_database_engine
    from backend.database.models import Base
    from backend.repositories.reading_repository import ReadingRepository
    from backend.repositories.data_source_repository import DataSourceRepository
    from backend.repositories.building_repository import BuildingRepository
    from backend.schemas.reading_analysis import ReadingInput, ReadingFilter
    from sqlalchemy.orm import Session
    engine = create_database_engine(tmp_path / "test.db")
    Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        source = DataSourceRepository(session).register_source("fixture.json", "a"*64)
        rows = [ReadingInput(timestamp="2016-01-01T00:00:00Z",building_id="32",meter=0,
                             meter_reading=0,primary_use="Office",square_feet=100),
                ReadingInput(timestamp="2016-01-01T01:00:00Z",building_id="32",meter=0,
                             meter_reading=None,primary_use="Office",square_feet=100)]
        repo = ReadingRepository(session)
        assert repo.add_readings(source.id,rows).inserted == 2
        assert repo.add_readings(source.id,rows).unchanged == 2
        assert repo.count_readings(source.id, ReadingFilter(end="2016-01-01T01:00:00Z")) == 1
        building = BuildingRepository(session)
        assert building.get_building("32").square_feet == 100
        meter = building.get_meters("32")[0]
        assert repo.get_reading(source.id,meter.id,rows[0].timestamp).meter_reading == 0
        assert [r.meter_reading for r in repo.get_history(source.id,meter.id,rows[0].timestamp,None)] == [0,None]
    engine.dispose()

@pytest.fixture
def db(tmp_path):
    from backend.database.connection import create_database_engine
    from backend.database.models import Base
    from sqlalchemy.orm import Session
    engine = create_database_engine(tmp_path/"repo.db")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
        session.rollback()
    engine.dispose()


def seed(db):
    from backend.repositories.data_source_repository import DataSourceRepository
    from backend.repositories.reading_repository import ReadingRepository
    from backend.schemas.reading_analysis import ReadingInput
    source = DataSourceRepository(db).register_source("fixture.json","b"*64)
    rows = [ReadingInput(building_id="32",meter=0,timestamp="2016-01-01T00:00:00Z",
                         meter_reading=0,square_feet=100,primary_use="Office"),
            ReadingInput(building_id="32",meter=0,timestamp="2016-01-01T01:00:00Z",
                         meter_reading=10,square_feet=100,primary_use="Office")]
    ReadingRepository(db).add_readings(source.id,rows)
    return source, rows


def test_metadata_and_source_repository_operations(db):
    from backend.schemas.repository_contracts import BuildingCreate, MeterCreate
    from backend.repositories.building_repository import BuildingRepository
    from backend.repositories.data_source_repository import DataSourceRepository
    b = BuildingRepository(db)
    data = BuildingCreate(id="A",name="A",primary_use="Office",square_feet=50)
    assert b.create_building(data).id == "A"
    assert b.create_building(data).id == "A"
    assert b.get_building("missing") is None
    assert [x.id for x in b.list_buildings("Office")] == ["A"]
    with pytest.raises(ValueError): b.create_building(data.model_copy(update={"square_feet":60}))
    meter = MeterCreate(building_id="A",meter_type=0,unit="kWh")
    assert b.add_meter(meter).id == b.add_meter(meter).id
    assert len(b.get_meters("A")) == 1
    with pytest.raises(ValueError): b.add_meter(meter.model_copy(update={"unit":"other"}))
    sources = DataSourceRepository(db)
    reg = sources.register_source("a.json","c"*64)
    assert sources.register_source("copy.json","c"*64).id == reg.id
    assert sources.find_by_hash("c"*64).id == sources.get_source(reg.id).id
    assert sources.get_source(999) is None


def test_factor_repository_half_open_ranges_and_overlap(db):
    from backend.schemas.repository_contracts import EmissionFactorCreate
    from backend.repositories.emission_factor_repository import EmissionFactorRepository
    from datetime import datetime,timezone
    repo = EmissionFactorRepository(db)
    a = EmissionFactorCreate(meter_type=0,factor=.4,source="demo",valid_to="2016-01-02")
    b = EmissionFactorCreate(meter_type=0,factor=.3,source="demo",valid_from="2016-01-02")
    first=repo.add_factor(a)
    assert repo.add_factor(a).id == first.id
    repo.add_factor(b)
    assert len(repo.list_factors(0)) == 2
    assert repo.get_factor(0,datetime(2016,1,2,tzinfo=timezone.utc)).factor == .3
    assert repo.get_factor(99,datetime(2016,1,2,tzinfo=timezone.utc)) is None
    with pytest.raises(ValueError):
        repo.add_factor(EmissionFactorCreate(meter_type=0,factor=.5,source="overlap"))


def test_analysis_publication_rejects_incomplete_run_and_preserves_prior(db):
    from backend.schemas.repository_contracts import AnalysisRunCreate, EmissionFactorCreate
    from backend.repositories.analysis_repository import AnalysisRepository
    from backend.repositories.emission_factor_repository import EmissionFactorRepository
    from backend.schemas.reading_analysis import AnalysisResult, ReadingFilter
    source, inputs=seed(db)
    EmissionFactorRepository(db).add_factor(EmissionFactorCreate(meter_type=0,factor=.4,source="demo"))
    repo=AnalysisRepository(db)
    config=AnalysisRunCreate(source_id=source.id,forecast_model_hash="c"*64,anomaly_model_hash="d"*64)
    a=repo.create_run(config)
    result=AnalysisResult(building_id="32",meter=0,timestamp="2016-01-01T00:00:00Z",
                          square_feet=100,primary_use="Office",meter_reading=0,prediction=5,
                          anomaly_flag=0,anomaly_score=10,severity="Normal",CO2=0,
                          forecast_CO2=2,emission_factor=.4,deviation=-5)
    assert repo.save_results(a.id,[result]) == 1
    with pytest.raises(ValueError): repo.complete_run(a.id)
    with pytest.raises(ValueError): repo.activate_run(a.id)
    other=result.model_copy(update={"timestamp":"2016-01-01T01:00:00Z","meter_reading":10,
                                  "anomaly_flag":1,"severity":"High","CO2":4,"deviation":5})
    assert repo.save_results(a.id,[other]) == 1
    repo.complete_run(a.id);repo.activate_run(a.id)
    assert repo.get_active_run().id == a.id
    assert repo.get_results(a.id,ReadingFilter(end="2016-01-01T01:00:00Z")) == [result]
    assert repo.get_anomalies(a.id) == [other]
    with pytest.raises(ValueError): repo.save_results(a.id,[result])
    b=repo.create_run(config);repo.fail_run(b.id)
    assert repo.get_active_run().id == a.id
    with pytest.raises(ValueError): repo.activate_run(b.id)
    c=repo.create_run(config);repo.save_results(c.id,[result,other]);repo.complete_run(c.id);repo.activate_run(c.id)
    assert repo.get_active_run().id == c.id and not a.is_active
    repo.activate_run(a.id)
    assert repo.get_active_run().id == a.id

def test_default_get_reads_published_snapshot_without_inference():
    from fastapi.testclient import TestClient
    from app import app
    from unittest.mock import patch
    with patch("backend.services.analysis_service.predict",side_effect=AssertionError("GET must not infer")),          patch("backend.services.analysis_service.detect_anomalies",side_effect=AssertionError("GET must not infer")):
        result = TestClient(app).get("/run")
        assert result.status_code == 200
        rows=result.json()
        assert len(rows)==5455 and all(r["prediction"] is not None for r in rows)
        assert rows[0]["meter_reading"] == rows[0]["CO2"] == 0

def test_migration_up_down_up(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from backend.database.connection import create_database_engine
    path=tmp_path/"migrated.db"
    monkeypatch.setenv("CARBONWISE_DB_PATH",str(path))
    cfg=Config("alembic.ini")
    command.upgrade(cfg,"head")
    engine=create_database_engine(path)
    assert len(inspect(engine).get_table_names())==8
    engine.dispose()
    command.downgrade(cfg,"base")
    engine=create_database_engine(path)
    assert inspect(engine).get_table_names()==["alembic_version"]
    engine.dispose()
    command.upgrade(cfg,"head")
    engine=create_database_engine(path)
    assert len(inspect(engine).get_table_names())==8
    engine.dispose()


@pytest.mark.parametrize("kind",["building","meter","source","reading","factor","run","result"])
def test_constraints_for_each_table(db, kind):
    from sqlalchemy.exc import IntegrityError
    from backend.database.models import (Building,Meter,DataSource,Reading,EmissionFactor,
                                        AnalysisRun,AnalysisResultRow)
    from backend.database.connection import utc_now
    from backend.schemas.repository_contracts import AnalysisRunCreate
    from backend.repositories.analysis_repository import AnalysisRepository
    from backend.repositories.data_source_repository import DataSourceRepository
    from sqlalchemy import select
    source,_=seed(db)
    reading=db.scalar(select(Reading).where(Reading.source_id==source.id))
    run=AnalysisRepository(db).create_run(AnalysisRunCreate(source_id=source.id,
        forecast_model_hash="e"*64,anomaly_model_hash="f"*64))
    other=DataSourceRepository(db).register_source("other.json","9"*64)
    cases={
      "building": Building(id="bad",square_feet=-1),
      "meter": Meter(building_id="missing",meter_type=0,unit="kWh"),
      "source": DataSource(name="duplicate",sha256=source.sha256,imported_at=utc_now(),record_count=0),
      "reading": Reading(source_id=source.id,meter_id=reading.meter_id,timestamp=reading.timestamp,meter_reading=1),
      "factor": EmissionFactor(meter_type=0,factor=-1,unit="kg CO2/kWh",source="bad"),
      "run": AnalysisRun(source_id=source.id,forecast_model_hash="e"*64,anomaly_model_hash="f"*64,
                         created_at=utc_now(),status="staging",is_active=True),
      "result": AnalysisResultRow(run_id=run.id,source_id=other.id,reading_id=reading.id,prediction=2),
    }
    with pytest.raises(IntegrityError):
        with db.begin_nested():
            db.add(cases[kind])
            db.flush()


def test_import_transaction_rolls_back_and_reimport_is_idempotent(tmp_path):
    import json
    from sqlalchemy import select,func
    from sqlalchemy.orm import Session
    from backend.database.connection import create_database_engine
    from backend.database.models import Base,DataSource,Reading,Building
    from backend.database.build_demo import import_source
    engine=create_database_engine(tmp_path/"import.db")
    Base.metadata.create_all(engine)
    path=tmp_path/"source.json"
    row={"building_id":"A","meter":0,"timestamp":"2016-01-01","meter_reading":0}
    path.write_text(json.dumps([row,row]),encoding="utf8")
    with pytest.raises(ValueError):
        with Session(engine) as session, session.begin():
            import_source(session,path)
    with Session(engine) as session:
        for table in [DataSource,Reading,Building]:
            assert session.scalar(select(func.count()).select_from(table))==0
    path.write_text(json.dumps([row]),encoding="utf8")
    with Session(engine) as session, session.begin():
        first=import_source(session,path)
        second=import_source(session,path)
        assert first.source_id==second.source_id and first.inserted==1 and second.unchanged==1
    engine.dispose()


def test_missing_database_is_503_and_readonly_rejects_write(tmp_path,monkeypatch):
    from sqlalchemy.exc import OperationalError
    from backend.database.connection import create_database_engine
    from backend.database.models import Base
    from fastapi.testclient import TestClient
    from app import app
    missing=tmp_path/"missing.db"
    monkeypatch.setenv("CARBONWISE_DB_PATH",str(missing))
    r=TestClient(app).get("/run")
    assert r.status_code==503 and not missing.exists()
    engine=create_database_engine(tmp_path/"db.sqlite")
    Base.metadata.create_all(engine)
    engine.dispose()
    ro=create_database_engine(tmp_path/"db.sqlite",read_only=True)
    with ro.connect() as connection:
        with pytest.raises(OperationalError):
            connection.exec_driver_sql("INSERT INTO buildings(id) VALUES ('forbidden')")
    ro.dispose()


def test_published_source_cannot_mutate_and_foreign_result_rejected(db):
    from backend.schemas.repository_contracts import AnalysisRunCreate
    from backend.repositories.analysis_repository import AnalysisRepository
    from backend.repositories.reading_repository import ReadingRepository
    from backend.schemas.reading_analysis import AnalysisResult, ReadingFilter
    source,rows=seed(db)
    repo=AnalysisRepository(db)
    run=repo.create_run(AnalysisRunCreate(source_id=source.id,forecast_model_hash="c"*64,anomaly_model_hash="d"*64))
    with pytest.raises(ValueError):
        repo.save_results(run.id,[AnalysisResult(building_id="unknown",meter=0,timestamp="2016-01-01T00:00:00Z")])
    results=[AnalysisResult(timestamp=r.timestamp.isoformat().replace("+00:00","Z"),building_id=r.building_id,
                            meter=r.meter,meter_reading=r.meter_reading,square_feet=r.square_feet,
                            primary_use=r.primary_use,prediction=3) for r in rows]
    repo.save_results(run.id,results);repo.complete_run(run.id);repo.activate_run(run.id)
    reader=ReadingRepository(db)
    assert len(reader.list_readings(source.id,ReadingFilter(building_id="32",meter=0)))==2
    assert reader.add_readings(source.id,rows).unchanged==2
    with pytest.raises(ValueError):
        reader.add_readings(source.id,[rows[0].model_copy(update={"meter_reading":999})])
    with pytest.raises(ValueError):
        reader.add_readings(source.id,[rows[0].model_copy(update={"timestamp":rows[0].timestamp.replace(hour=2)})])


def test_sqlite_snapshot_matches_json_and_post_does_not_write(monkeypatch):
    import hashlib
    from pathlib import Path
    from fastapi.testclient import TestClient
    from app import app
    from backend.database.connection import DEFAULT_DB
    client=TestClient(app)
    before=hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest()
    sql=client.get("/run").json()
    summary=client.get("/api/summary").json()
    assert summary["groups"][0]["expected_hours"]==8784
    assert summary["groups"][0]["record_count"]==5455
    from backend.schemas.reading_analysis import READING_BATCH_ADAPTER
    from backend.services.analysis_service import get_analysis_service
    source = READING_BATCH_ADAPTER.validate_json(Path("data/samples/sample_real.json").read_bytes())
    original = [row.model_dump() for row in get_analysis_service().analyze(source)]
    assert len(sql)==len(original)==5455
    for a,b in zip(sql,original):
        for key in a:
            if isinstance(a[key], float) and isinstance(b[key],float):
                assert a[key]==pytest.approx(b[key],abs=1e-7)
            else:
                assert a[key]==b[key], (key,a,b)
    row={"timestamp":"2016-01-01","building_id":"32","meter":0,"meter_reading":0}
    assert client.post("/run",json=[row]).status_code==200
    assert client.post("/api/forecast",json=[row]).status_code==200
    assert hashlib.sha256(DEFAULT_DB.read_bytes()).hexdigest()==before

def test_publish_workflow_idempotent_and_failure_keeps_active(tmp_path):
    from sqlalchemy import select,func
    from sqlalchemy.orm import Session
    from backend.database.connection import create_database_engine
    from backend.database.models import Base,AnalysisRun,DataSource
    from backend.database.build_demo import publish_source
    from backend.services.analysis_service import AnalysisService
    from backend.services.carbon_service import carbon_pipeline
    from backend.repositories.analysis_repository import AnalysisRepository
    from backend.repositories.data_source_repository import DataSourceRepository
    from backend.repositories.reading_repository import ReadingRepository
    engine=create_database_engine(tmp_path/"publish.db")
    Base.metadata.create_all(engine)
    def predictor(frame):
        return frame.assign(prediction=3.)
    def anomaly(frame):
        return frame.assign(anomaly_flag=0,anomaly_score=.1,severity="Normal")
    service=AnalysisService(predictor,anomaly,carbon_pipeline)
    with Session(engine) as session, session.begin():
        source, rows=seed(session)
        run=publish_source(session,source.id,"a"*64,"b"*64,service)
        active_id=run.id
        assert publish_source(session,source.id,"a"*64,"b"*64,service).id==active_id
    def broken(frame):
        raise RuntimeError("simulated model outage")
    with pytest.raises(ValueError,match="Forecast stage unavailable"):
        with Session(engine) as session, session.begin():
            other=DataSourceRepository(session).register_source("other.json","e"*64)
            ReadingRepository(session).add_readings(other.id,rows)
            publish_source(session,other.id,"c"*64,"d"*64,AnalysisService(broken,anomaly,carbon_pipeline))
    with Session(engine) as session:
        assert AnalysisRepository(session).get_active_run().id==active_id
        assert session.scalar(select(func.count()).select_from(AnalysisRun))==1
        assert session.scalar(select(func.count()).select_from(DataSource))==1
    engine.dispose()


def test_v1_bundle_and_source_artifact_integrity():
    import json,hashlib,sqlite3
    from pathlib import Path
    root=Path.cwd()
    config=json.loads((root/"vercel.json").read_text(encoding="utf8"))
    assert "data/carbonwise.db" in config["functions"]["api/index.py"]["includeFiles"]
    with sqlite3.connect(root/"data/carbonwise.db") as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()==("ok",)
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        digest=connection.execute("SELECT sha256 FROM data_sources").fetchone()[0]
        assert digest==hashlib.sha256((root/"data/samples/sample_real.json").read_bytes()).hexdigest()
        active=connection.execute("SELECT forecast_model_hash,anomaly_model_hash FROM analysis_runs WHERE is_active=1").fetchone()
        assert active==tuple(json.loads((root/"models"/name).read_text())["artifact_sha256"]
                             for name in ["selection.json","anomaly_selection.json"])

def test_post_uses_database_factor_policy(tmp_path,monkeypatch):
    from backend.database.connection import create_database_engine
    from backend.database.models import Base
    from backend.schemas.repository_contracts import EmissionFactorCreate
    from backend.repositories.emission_factor_repository import EmissionFactorRepository
    from sqlalchemy.orm import Session
    from fastapi.testclient import TestClient
    from app import app
    path=tmp_path/"factors.db"
    engine=create_database_engine(path)
    Base.metadata.create_all(engine)
    with Session(engine) as session,session.begin():
        EmissionFactorRepository(session).add_factor(EmissionFactorCreate(meter_type=0,factor=.7,source="fixture"))
    engine.dispose()
    monkeypatch.setenv("CARBONWISE_DB_PATH",str(path))
    result=TestClient(app).post("/run",json=[{"timestamp":"2016-01-01","building_id":"A","meter":0,"meter_reading":100}])
    assert result.status_code==200
    assert result.json()[0]["CO2"]==70 and result.json()[0]["emission_factor"]==.7

def test_legacy_json_setting_cannot_bypass_missing_sqlite(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import app
    missing=tmp_path/"missing.db"
    monkeypatch.setenv("CARBONWISE_DB_PATH", str(missing))
    monkeypatch.setenv("CARBONWISE_DATA_BACKEND", "json")
    response=TestClient(app).get("/run")
    assert response.status_code==503
    assert not missing.exists()
