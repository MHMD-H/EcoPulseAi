"""Versioned results and transactional publication."""
import math
from datetime import datetime
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session
from backend.database.connection import utc_now, utc_storage, utc_read
from backend.schemas.repository_contracts import AnalysisRunCreate
from backend.database.models import (AnalysisRun, AnalysisResultRow, DataSource,
                                     Reading, Meter, Building, EmissionFactor)
from backend.repositories.emission_factor_repository import EmissionFactorRepository
from backend.repositories.reading_repository import reading_query
from backend.schemas.reading_analysis import AnalysisResult, ReadingFilter


class AnalysisRepository:
    def __init__(self, session: Session):
        self.session = session

    def create_run(self, config: AnalysisRunCreate) -> AnalysisRun:
        row = AnalysisRun(**config.model_dump(), created_at=utc_now(), status="staging", is_active=False)
        self.session.add(row)
        self.session.flush()
        return row

    def _run(self, run_id: int) -> AnalysisRun:
        row = self.session.get(AnalysisRun, run_id)
        if row is None:
            raise ValueError("Unknown analysis run")
        return row

    def save_results(self, run_id: int, results: list[AnalysisResult]) -> int:
        run = self._run(run_id)
        if run.status != "staging":
            raise ValueError("Only staging runs can accept results")
        identities = {(b.id, m.meter_type, r.timestamp): (r, b) for r, m, b in
                      self.session.execute(reading_query(run.source_id, ReadingFilter()))}
        existing = set(self.session.scalars(select(AnalysisResultRow.reading_id).where(
            AnalysisResultRow.run_id == run_id)))
        factor_at = EmissionFactorRepository(self.session).snapshot_lookup()
        for value in results:
            timestamp = utc_storage(datetime.fromisoformat(value.timestamp))
            pair = identities.get((value.building_id, value.meter, timestamp))
            if pair is None:
                raise ValueError("Result does not belong to the run source")
            reading, building = pair
            if reading.id in existing:
                raise ValueError("Duplicate analysis result")
            if (value.meter_reading != reading.meter_reading or value.square_feet != building.square_feet
                    or value.primary_use != building.primary_use):
                raise ValueError("Result actual data differs from source")
            factor = factor_at(value.meter, utc_read(timestamp)) if value.emission_factor is not None else None
            if value.emission_factor is not None and (factor is None or not math.isclose(factor.factor, value.emission_factor)):
                raise ValueError("Result emission factor differs from stored policy")
            if factor is None and (value.CO2 is not None or value.forecast_CO2 is not None):
                raise ValueError("Emissions require a stored factor")
            for computed, base in [(value.CO2, reading.meter_reading), (value.forecast_CO2, value.prediction)]:
                if computed is not None and (base is None or not math.isclose(computed, base * factor.factor, abs_tol=1e-8)):
                    raise ValueError("Stored emissions disagree with the source and factor")
            self.session.add(AnalysisResultRow(run_id=run.id, source_id=run.source_id, reading_id=reading.id,
                prediction=value.prediction, anomaly_flag=value.anomaly_flag, anomaly_score=value.anomaly_score,
                severity=value.severity, emission_factor_id=factor.id if factor else None,
                co2=value.CO2, forecast_co2=value.forecast_CO2, deviation=value.deviation))
            existing.add(reading.id)
        self.session.flush()
        return len(results)

    def complete_run(self, run_id: int) -> AnalysisRun:
        run = self._run(run_id)
        if run.status != "staging":
            raise ValueError("Only a staging run can be completed")
        expected = self.session.scalar(select(func.count()).select_from(Reading).where(Reading.source_id == run.source_id))
        actual = self.session.scalar(select(func.count()).select_from(AnalysisResultRow).where(AnalysisResultRow.run_id == run_id))
        if not expected or expected != actual:
            raise ValueError("Cannot complete an empty or incomplete analysis run")
        run.status = "complete"
        self.session.flush()
        return run

    def fail_run(self, run_id: int) -> AnalysisRun:
        run = self._run(run_id)
        if run.status != "staging":
            raise ValueError("Only a staging run can fail")
        run.status = "failed"
        self.session.flush()
        return run

    def activate_run(self, run_id: int) -> AnalysisRun:
        run = self._run(run_id)
        if run.status != "complete":
            raise ValueError("Only a completed run can be active")
        self.session.execute(update(AnalysisRun).where(AnalysisRun.is_active.is_(True)).values(is_active=False))
        self.session.flush()
        run.is_active = True
        self.session.flush()
        return run

    def get_active_run(self, source_id: int | None = None) -> AnalysisRun | None:
        query = select(AnalysisRun).where(AnalysisRun.is_active.is_(True), AnalysisRun.status == "complete")
        if source_id is not None:
            query = query.where(AnalysisRun.source_id == source_id)
        return self.session.scalar(query)

    def _results(self, run_id: int, selection: ReadingFilter, anomalies: bool = False) -> list[AnalysisResult]:
        run = self._run(run_id)
        query = reading_query(run.source_id, selection).join(
            AnalysisResultRow, AnalysisResultRow.reading_id == Reading.id).where(
            AnalysisResultRow.run_id == run_id).outerjoin(EmissionFactor, AnalysisResultRow.emission_factor_id == EmissionFactor.id)
        query = query.add_columns(AnalysisResultRow, EmissionFactor).order_by(Reading.timestamp, Reading.id)
        if anomalies:
            query = query.where(AnalysisResultRow.anomaly_flag.is_(True))
        return [AnalysisResult(timestamp=utc_read(r.timestamp).isoformat().replace("+00:00","Z"),
                 building_id=b.id, meter=m.meter_type, square_feet=b.square_feet, primary_use=b.primary_use,
                 meter_reading=r.meter_reading, prediction=a.prediction,
                 anomaly_flag=int(a.anomaly_flag) if a.anomaly_flag is not None else None,
                 anomaly_score=a.anomaly_score, severity=a.severity, CO2=a.co2, forecast_CO2=a.forecast_co2,
                 emission_factor=f.factor if f is not None else None, deviation=a.deviation)
                for r,m,b,a,f in self.session.execute(query)]

    def get_results(self, run_id: int, selection: ReadingFilter | None = None) -> list[AnalysisResult]:
        return self._results(run_id, selection or ReadingFilter())

    def get_anomalies(self, run_id: int, selection: ReadingFilter | None = None) -> list[AnalysisResult]:
        return self._results(run_id, selection or ReadingFilter(), anomalies=True)
