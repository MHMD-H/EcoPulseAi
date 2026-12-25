"""Public request and response contracts for reading analysis."""
from datetime import datetime, timezone
import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

MAX_BATCH_ROWS = 10_000
MAX_REQUEST_BYTES = 8 * 1024 * 1024

Numeric = Annotated[float, Field(allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
MissingFlag = Annotated[int, Field(ge=0, le=1)]
Meter = Annotated[int, Field(ge=0, le=2_147_483_647)]


def utc_datetime(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class ReadingInput(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    timestamp: datetime
    building_id: Annotated[str, Field(min_length=1, max_length=128)]
    meter: Meter
    site_id: Annotated[int, Field(ge=0)] | None = None
    meter_reading: NonNegative | None = None
    primary_use: Annotated[str, Field(max_length=128)] | None = None
    square_feet: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    building_age: NonNegative | None = None
    occupancy_rate: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    air_temperature: Numeric | None = None
    cloud_coverage: Numeric | None = None
    dew_temperature: Numeric | None = None
    precip_depth_1_hr: Numeric | None = None
    sea_level_pressure: Numeric | None = None
    wind_direction: Numeric | None = None
    wind_speed: Numeric | None = None
    air_temperature_missing: MissingFlag | None = None
    dew_temperature_missing: MissingFlag | None = None
    sea_level_pressure_missing: MissingFlag | None = None
    wind_speed_missing: MissingFlag | None = None
    wind_direction_missing: MissingFlag | None = None
    cloud_coverage_missing: MissingFlag | None = None

    @field_validator("building_id", mode="before")
    @classmethod
    def normalize_identity(cls, value):
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError("building_id must be a nonempty string or number")
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("building_id must be finite")
            if value.is_integer():
                value = int(value)
        return str(value).strip()

    @field_validator("timestamp", mode="before")
    @classmethod
    def timestamp_input(cls, value):
        if not isinstance(value, (str, datetime)):
            raise ValueError("timestamp must be an ISO date or timestamp")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value):
        return utc_datetime(value)

    @field_validator("meter", "meter_reading", "square_feet", "building_age", "occupancy_rate",
                     "air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr",
                     "sea_level_pressure", "wind_direction", "wind_speed", mode="before")
    @classmethod
    def reject_boolean_number(cls, value):
        if isinstance(value, bool):
            raise ValueError("numeric reading fields cannot be booleans")
        return value


ReadingBatch = Annotated[list[ReadingInput], Field(max_length=MAX_BATCH_ROWS)]
READING_BATCH_ADAPTER = TypeAdapter(ReadingBatch)


class AnalysisResult(BaseModel):
    timestamp: str
    building_id: str
    meter: int
    square_feet: Numeric | None = None
    primary_use: str | None = None
    meter_reading: NonNegative | None = None
    prediction: NonNegative | None = None
    anomaly_flag: Annotated[int, Field(ge=0, le=1)] | None = None
    anomaly_score: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)] | None = None
    severity: str | None = None
    CO2: NonNegative | None = None
    forecast_CO2: NonNegative | None = None
    emission_factor: NonNegative | None = None
    deviation: Numeric | None = None

class ForecastResult(BaseModel):
    timestamp: str
    building_id: str
    meter: int
    prediction: NonNegative | None = None


class ReadingFilter(BaseModel):
    building_id: Annotated[str, Field(min_length=1, max_length=128)] | None = None
    meter: Meter | None = None
    start: datetime | None = None
    end: datetime | None = None

    @field_validator("start", "end")
    @classmethod
    def normalize_period(cls, value):
        return utc_datetime(value) if value is not None else None

    @model_validator(mode="after")
    def chronological_period(self):
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("start must be earlier than the exclusive end")
        return self


class MeterSummary(BaseModel):
    building_id: str
    meter: int
    record_count: int
    observed_count: int
    predicted_count: int
    anomaly_evaluated_count: int
    anomaly_count: int | None
    co2_count: int
    forecast_co2_count: int
    expected_hours: int
    observed_hours: int
    coverage_pct: Numeric | None
    total_actual_reading: Numeric | None
    total_forecast_reading: Numeric | None
    total_CO2: Numeric | None
    total_forecast_CO2: Numeric | None


class SummaryResult(BaseModel):
    source: str
    start: datetime | None
    end_exclusive: datetime | None
    groups: list[MeterSummary]
