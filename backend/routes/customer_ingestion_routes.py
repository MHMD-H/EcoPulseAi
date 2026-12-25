"""Typed ingestion HTTP operations."""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from backend.schemas.customer_ingestion import CsvUpload, IngestionPreview, IngestionReceipt
from backend.services.analysis_service import AnalysisService, get_analysis_service
from backend.services.ingestion_service import IngestionInvalid, commit_upload, prepare_upload

logger = logging.getLogger(__name__)
ingestion_router = APIRouter(prefix="/api/ingestion", tags=["Customer ingestion"])
AnalysisDep = Annotated[AnalysisService, Depends(get_analysis_service)]


@ingestion_router.post("/preview")
def preview(upload: CsvUpload) -> IngestionPreview:
    return prepare_upload(upload)[0]


@ingestion_router.post("/commit")
def commit(upload: CsvUpload, service: AnalysisDep) -> IngestionReceipt:
    try:
        return commit_upload(upload, service)
    except IngestionInvalid as exc:
        raise HTTPException(status_code=422, detail=exc.preview.model_dump(mode="json")) from exc
    except Exception as exc:
        logger.error("Customer snapshot publication failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Customer processing unavailable. A writable local database and working trained models are required.") from exc
