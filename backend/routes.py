"""HTTP adapters for analysis and historical readings."""
from typing import Annotated

from fastapi import APIRouter, Depends

from backend.adapters import InvalidReadings
from backend.repository import JsonReadingRepository, RepositoryUnavailable, get_repository
from backend.schemas import ReadingBatch, AnalysisResult
from backend.services import AnalysisService, get_analysis_service

legacy_router = APIRouter(tags=["Compatibility"])
analytics_router = APIRouter(prefix="/api", tags=["Analytics"])

AnalysisDep = Annotated[AnalysisService, Depends(get_analysis_service)]
RepositoryDep = Annotated[JsonReadingRepository, Depends(get_repository)]


def analyze_demo(repository: JsonReadingRepository, service: AnalysisService) -> list[AnalysisResult]:
    try:
        return service.analyze(repository.read())
    except InvalidReadings as exc:
        raise RepositoryUnavailable("Historical readings unavailable") from exc


@legacy_router.post("/run")
def run_pipeline(data: ReadingBatch, service: AnalysisDep) -> list[AnalysisResult]:
    return service.analyze(data)


@legacy_router.get("/run")
def demo_pipeline(repository: RepositoryDep, service: AnalysisDep) -> list[AnalysisResult]:
    return analyze_demo(repository, service)
