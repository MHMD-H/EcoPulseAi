"""Offline import and publication of the existing historical demo."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from sqlalchemy.orm import Session
from backend.services.carbon_service import EMISSION_FACTORS, carbon_pipeline
from backend.database.connection import create_database_engine, database_path
from backend.schemas.repository_contracts import AnalysisRunCreate, EmissionFactorCreate
from backend.repositories.analysis_repository import AnalysisRepository
from backend.repositories.data_source_repository import DataSourceRepository
from backend.repositories.emission_factor_repository import EmissionFactorRepository
from backend.repositories.reading_repository import ReadingRepository
from backend.schemas.reading_analysis import READING_BATCH_ADAPTER
from backend.services.analysis_service import AnalysisService, get_analysis_service

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data/samples/sample_real.json"


def import_source(session: Session, path: Path):
    content = Path(path).read_bytes()
    rows = READING_BATCH_ADAPTER.validate_json(content)
    if not rows:
        raise ValueError("Cannot import an empty historical source")
    source = DataSourceRepository(session).register_source(Path(path).name, hashlib.sha256(content).hexdigest())
    return ReadingRepository(session).add_readings(source.id, rows)


def seed_factors(session: Session):
    repo = EmissionFactorRepository(session)
    for meter, factor in EMISSION_FACTORS.items():
        if not repo.list_factors(meter):
            repo.add_factor(EmissionFactorCreate(meter_type=meter, factor=factor, source="Illustrative demo assumption"))
    return repo


def verified_hash(manifest_name: str) -> str:
    manifest = json.loads((ROOT / "models" / manifest_name).read_text(encoding="utf8"))
    digest = hashlib.sha256((ROOT / "models" / manifest["artifact"]).read_bytes()).hexdigest()
    if digest != manifest["artifact_sha256"]:
        raise ValueError("Model artifact does not match its manifest")
    return digest


def publish_source(session: Session, source_id: int, forecast_hash: str, anomaly_hash: str,
                   service: AnalysisService | None = None):
    repo = AnalysisRepository(session)
    factors = seed_factors(session)
    factor_at = factors.snapshot_lookup()
    source = DataSourceRepository(session).get_source(source_id)
    if source is None:
        raise ValueError("Unknown source")
    def factor_lookup(meter, timestamp):
        factor = factor_at(meter, timestamp)
        return factor.factor if factor else None

    selected = repo.get_active_run(source_id)
    if selected and (selected.forecast_model_hash, selected.anomaly_model_hash) == (forecast_hash, anomaly_hash):
        stored = repo.get_results(selected.id)
        if all(row.emission_factor == factor_lookup(row.meter, datetime.fromisoformat(row.timestamp)) for row in stored):
            return selected

    original = service or get_analysis_service()
    analysis = AnalysisService(original.predictor, original.anomaly_detector,
                               lambda frame: carbon_pipeline(frame, factor_lookup=factor_lookup))
    readings = ReadingRepository(session).list_readings(source_id)
    run = repo.create_run(AnalysisRunCreate(source_id=source_id, forecast_model_hash=forecast_hash,
                                           anomaly_model_hash=anomaly_hash))
    results = analysis.analyze(readings)
    if any(row.prediction is None for row in results):
        raise ValueError("Forecast stage unavailable; do not publish incomplete analysis")
    if any(row.meter_reading is not None and row.anomaly_flag is None for row in results):
        raise ValueError("Anomaly stage unavailable; do not publish incomplete analysis")
    for row in results:
        expected = factor_at(row.meter, datetime.fromisoformat(row.timestamp))
        if expected is not None and (row.emission_factor is None or
                                     (row.meter_reading is not None and row.CO2 is None) or
                                     (row.prediction is not None and row.forecast_CO2 is None)):
            raise ValueError("Carbon stage unavailable; do not publish incomplete analysis")
    repo.save_results(run.id, results)
    repo.complete_run(run.id)
    return repo.activate_run(run.id)


def main(path=SAMPLE, db_path=None):
    engine = create_database_engine(db_path or database_path())
    try:
        with Session(engine, expire_on_commit=False) as session, session.begin():
            receipt = import_source(session, Path(path))
            run = publish_source(session, receipt.source_id, verified_hash("selection.json"),
                                 verified_hash("anomaly_selection.json"))
        print(f"Source {receipt.source_id}: {receipt.inserted} inserted, {receipt.unchanged} unchanged; active run {run.id}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SAMPLE)
    parser.add_argument("--db", type=Path)
    args = parser.parse_args()
    main(args.source, args.db)
