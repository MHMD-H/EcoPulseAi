"""FastAPI application composition and safe HTTP error handling."""
import logging
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.adapters import InvalidReadings
from backend.repositories.historical_repository import RepositoryUnavailable
from backend.request_limits import RequestSizeLimit
from backend.routes.analysis_routes import analytics_router, legacy_router
from backend.routes.customer_ingestion_routes import ingestion_router

logger = logging.getLogger(__name__)
LOOPBACK_ORIGIN = r"^https?://(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?$"


async def invalid_readings(request: Request, exc: InvalidReadings):
    logger.warning("Rejected %d readings: %s", exc.rejected_rows, exc)
    return JSONResponse(status_code=422, content={"detail": str(exc)})


async def invalid_request(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    indices = {e["loc"][1] for e in errors
               if len(e["loc"]) > 1 and e["loc"][0] == "body" and isinstance(e["loc"][1], int)}
    rejected = len(indices) if isinstance(exc.body, list) else 0
    if isinstance(exc.body, list) and any(e["loc"] == ("body",) for e in errors):
        rejected = len(exc.body)
    logger.warning("Rejected request %s %s: %d reading(s), %d issue(s), reasons=%s",
                   request.method, request.url.path, rejected, len(errors),
                   ", ".join(sorted({e["type"] for e in errors})))
    detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in errors[:20]]
    return JSONResponse(status_code=422, content={"detail": detail, "error_count": len(errors)})


async def unavailable_repository(request: Request, exc: RepositoryUnavailable):
    logger.error("Historical repository unavailable", exc_info=exc)
    return JSONResponse(status_code=503, content={"detail": "Historical readings unavailable"})


async def unexpected_failure(request: Request, exc: Exception):
    logger.error("Unhandled analysis error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Analysis failed"})


def create_app() -> FastAPI:
    app = FastAPI(title="CarbonWise AI")
    origins = [origin.strip() for origin in os.getenv("CARBONWISE_ALLOWED_ORIGINS", "").split(",")]
    app.add_middleware(RequestSizeLimit)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin for origin in origins if origin and origin != "*"],
        allow_origin_regex=LOOPBACK_ORIGIN,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Accept", "X-CarbonWise-Dataset"],
    )
    app.include_router(legacy_router)
    app.include_router(analytics_router)
    app.include_router(ingestion_router)
    app.add_exception_handler(InvalidReadings, invalid_readings)
    app.add_exception_handler(RequestValidationError, invalid_request)
    app.add_exception_handler(RepositoryUnavailable, unavailable_repository)
    app.add_exception_handler(Exception, unexpected_failure)
    return app


app = create_app()
