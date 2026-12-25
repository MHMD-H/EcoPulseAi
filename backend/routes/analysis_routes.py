"""HTTP adapters for analysis and historical readings."""
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from backend.repositories.historical_repository import SQLiteHistoricalRepository, get_repository
from backend.schemas.reading_analysis import ReadingBatch, AnalysisResult, ForecastResult, ReadingFilter, SummaryResult
from backend.services.analytics_service import summarize_results
from backend.services.analysis_service import AnalysisService, get_analysis_service

legacy_router = APIRouter(tags=["Compatibility"])
analytics_router = APIRouter(prefix="/api", tags=["Analytics"])

AnalysisDep = Annotated[AnalysisService, Depends(get_analysis_service)]
RepositoryDep = Annotated[SQLiteHistoricalRepository, Depends(get_repository)]


@legacy_router.post("/run")
def run_pipeline(data: ReadingBatch, service: AnalysisDep) -> list[AnalysisResult]:
    return service.analyze(data)


@legacy_router.get("/run")
def demo_pipeline(repository: RepositoryDep) -> list[AnalysisResult]:
    return repository.get_results()

FilterDep = Annotated[ReadingFilter, Query()]


@analytics_router.get("/series")
def series(repository: RepositoryDep, selection: FilterDep) -> list[AnalysisResult]:
    return repository.get_results(selection)


@analytics_router.get("/anomalies")
def anomalies(repository: RepositoryDep, selection: FilterDep) -> list[AnalysisResult]:
    return repository.get_anomalies(selection)


@analytics_router.get("/summary")
def summary(repository: RepositoryDep, selection: FilterDep) -> SummaryResult:
    rows = repository.get_results(selection)
    return summarize_results(rows, selection, repository.source)


@analytics_router.post("/forecast")
def forecast(data: ReadingBatch, service: AnalysisDep) -> list[ForecastResult]:
    return service.forecast(data)
