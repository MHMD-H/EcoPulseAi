"""Read the immutable published SQLite snapshot per HTTP request."""
from collections.abc import Iterator
from typing import Annotated
from fastapi import Header
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.database.connection import create_database_engine, database_path
from backend.database.customer_storage import DATASET_HEADER, customer_path
from backend.repositories.analysis_repository import AnalysisRepository
from backend.repositories.data_source_repository import DataSourceRepository
from backend.schemas.reading_analysis import AnalysisResult, ReadingFilter


class RepositoryUnavailable(RuntimeError):
    pass


class SQLiteHistoricalRepository:
    def __init__(self, session: Session):
        self.results = AnalysisRepository(session)
        self.run = self.results.get_active_run()
        if self.run is None:
            raise RepositoryUnavailable("Historical analysis unavailable")
        self.dataset = DataSourceRepository(session).get_source(self.run.source_id)
        if self.dataset is None:
            raise RepositoryUnavailable("Historical source unavailable")

    @property
    def source(self) -> str:
        return self.dataset.name

    def get_results(self, selection: ReadingFilter | None = None) -> list[AnalysisResult]:
        return self.results.get_results(self.run.id, selection)

    def get_anomalies(self, selection: ReadingFilter | None = None) -> list[AnalysisResult]:
        return self.results.get_anomalies(self.run.id, selection)


def get_repository(dataset: Annotated[str | None, Header(alias=DATASET_HEADER)] = None) -> Iterator[SQLiteHistoricalRepository]:
    try:
        path = customer_path(dataset) if dataset is not None else database_path()
    except ValueError as exc:
        raise RepositoryUnavailable("Selected historical dataset unavailable") from exc
    engine = create_database_engine(path, read_only=True)
    try:
        with Session(engine) as session:
            yield SQLiteHistoricalRepository(session)
    except SQLAlchemyError as exc:
        raise RepositoryUnavailable("Historical database unavailable") from exc
    finally:
        engine.dispose()
