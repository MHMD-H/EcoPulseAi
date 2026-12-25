"""Validated inputs and receipts for database operations."""
from datetime import datetime
from typing import Annotated
from pydantic import BaseModel, Field, field_validator, model_validator
from backend.schemas.reading_analysis import Meter, NonNegative, utc_datetime

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class BuildingCreate(BaseModel):
    id: Annotated[str, Field(min_length=1, max_length=128)]
    name: str | None = None
    primary_use: str | None = None
    square_feet: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    site_id: int | None = None


class MeterCreate(BaseModel):
    building_id: str
    meter_type: Meter
    unit: Annotated[str, Field(min_length=1, max_length=32)]


class EmissionFactorCreate(BaseModel):
    meter_type: Meter
    factor: NonNegative
    unit: Annotated[str, Field(min_length=1, max_length=32)] = "kg CO2/kWh"
    source: Annotated[str, Field(min_length=1, max_length=255)]
    valid_from: datetime | None = None
    valid_to: datetime | None = None

    @field_validator("valid_from", "valid_to")
    @classmethod
    def normalize(cls, value):
        return utc_datetime(value) if value is not None else None

    @model_validator(mode="after")
    def period(self):
        if self.valid_from and self.valid_to and self.valid_from >= self.valid_to:
            raise ValueError("Invalid factor period")
        return self


class ImportResult(BaseModel):
    source_id: int
    inserted: int
    unchanged: int


class AnalysisRunCreate(BaseModel):
    source_id: int
    forecast_model_hash: Hash
    anomaly_model_hash: Hash
