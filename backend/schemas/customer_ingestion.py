"""Customer CSV intake contracts."""
from datetime import datetime
from typing import Annotated, Literal
from pydantic import BaseModel, Field

MAX_INGESTION_ROWS = 50_000
FileKind = Literal["readings", "buildings", "weather"]


class CsvUpload(BaseModel):
    readings_csv: Annotated[str, Field(min_length=1)]
    buildings_csv: str | None = None
    weather_csv: str | None = None
    mappings: dict[FileKind, dict[str, str]] = Field(default_factory=dict)


class IngestionPreview(BaseModel):
    valid: bool = False
    record_count: int = 0
    building_count: int = 0
    meter_count: int = 0
    start: datetime | None = None
    end: datetime | None = None
    mappings: dict[str, dict[str, str]] = Field(default_factory=dict)
    ignored_columns: dict[str, list[str]] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class IngestionReceipt(BaseModel):
    dataset_token: str
    source: str
    record_count: int
    building_count: int
    meter_count: int
    run_id: int
    warnings: list[str]
