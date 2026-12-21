"""FastAPI application composition."""
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.adapters import InvalidReadings
from backend.repository import RepositoryUnavailable
from backend.request_limits import RequestSizeLimit
from backend.routes import analytics_router, legacy_router

logger = logging.getLogger(__name__)
app = FastAPI(title="CarbonWise AI")
app.add_middleware(RequestSizeLimit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(legacy_router)
app.include_router(analytics_router)


@app.exception_handler(InvalidReadings)
async def invalid_readings(request: Request, exc: InvalidReadings):
    logger.warning("Rejected %d readings: %s", exc.rejected_rows, exc)
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(RepositoryUnavailable)
async def unavailable_repository(request: Request, exc: RepositoryUnavailable):
    logger.exception("Historical repository unavailable")
    return JSONResponse(status_code=503, content={"detail": "Historical readings unavailable"})


@app.exception_handler(Exception)
async def unexpected_failure(request: Request, exc: Exception):
    logger.exception("Unhandled analysis error")
    return JSONResponse(status_code=500, content={"detail": "Analysis failed"})
