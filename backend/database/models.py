"""The approved seven-table historical analysis schema."""
from datetime import datetime
from sqlalchemy import (Boolean, CheckConstraint, DateTime, Float, ForeignKey,
                        ForeignKeyConstraint, Index, Integer, String, UniqueConstraint, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Building(Base):
    __tablename__ = "buildings"
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str | None] = mapped_column(String(128))
    primary_use: Mapped[str | None] = mapped_column(String(128))
    square_feet: Mapped[float | None] = mapped_column(Float)
    site_id: Mapped[int | None] = mapped_column(Integer)
    __table_args__ = (CheckConstraint("length(trim(id)) > 0", name="building_id_nonempty"),
                      CheckConstraint("square_feet > 0", name="building_area_positive"))


class Meter(Base):
    __tablename__ = "meters"
    id: Mapped[int] = mapped_column(primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.id"), index=True)
    meter_type: Mapped[int]
    unit: Mapped[str] = mapped_column(String(32))
    __table_args__ = (UniqueConstraint("building_id", "meter_type", name="uq_building_meter"),
                      CheckConstraint("meter_type >= 0", name="meter_type_nonnegative"))


class DataSource(Base):
    __tablename__ = "data_sources"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    imported_at: Mapped[datetime] = mapped_column(DateTime)
    record_count: Mapped[int]
    __table_args__ = (CheckConstraint("length(sha256) = 64", name="source_hash_length"),
                      CheckConstraint("record_count >= 0", name="source_count_nonnegative"))


class Reading(Base):
    __tablename__ = "readings"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    meter_id: Mapped[int] = mapped_column(ForeignKey("meters.id"))
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    meter_reading: Mapped[float | None]
    building_age: Mapped[float | None]
    occupancy_rate: Mapped[float | None]
    air_temperature: Mapped[float | None]
    cloud_coverage: Mapped[float | None]
    dew_temperature: Mapped[float | None]
    precip_depth_1_hr: Mapped[float | None]
    sea_level_pressure: Mapped[float | None]
    wind_direction: Mapped[float | None]
    wind_speed: Mapped[float | None]
    air_temperature_missing: Mapped[int | None]
    dew_temperature_missing: Mapped[int | None]
    sea_level_pressure_missing: Mapped[int | None]
    wind_speed_missing: Mapped[int | None]
    wind_direction_missing: Mapped[int | None]
    cloud_coverage_missing: Mapped[int | None]
    __table_args__ = (
        UniqueConstraint("source_id", "meter_id", "timestamp", name="uq_reading_identity"),
        UniqueConstraint("id", "source_id", name="uq_reading_source_link"),
        Index("ix_readings_source_time", "source_id", "timestamp"),
        CheckConstraint("meter_reading >= 0", name="reading_nonnegative"),
        CheckConstraint("building_age >= 0", name="age_nonnegative"),
        CheckConstraint("occupancy_rate BETWEEN 0 AND 1", name="occupancy_range"),
        *(CheckConstraint(f"{flag} IN (0, 1)", name=f"ck_{flag}") for flag in (
            "air_temperature_missing", "dew_temperature_missing", "sea_level_pressure_missing",
            "wind_speed_missing", "wind_direction_missing", "cloud_coverage_missing")),
    )


class EmissionFactor(Base):
    __tablename__ = "emission_factors"
    id: Mapped[int] = mapped_column(primary_key=True)
    meter_type: Mapped[int] = mapped_column(index=True)
    factor: Mapped[float]
    unit: Mapped[str] = mapped_column(String(32))
    source: Mapped[str] = mapped_column(String(255))
    valid_from: Mapped[datetime | None] = mapped_column(DateTime)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime)
    __table_args__ = (CheckConstraint("meter_type >= 0 AND factor >= 0", name="factor_nonnegative"),
                      CheckConstraint("valid_from < valid_to", name="factor_period"))


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"), index=True)
    forecast_model_hash: Mapped[str] = mapped_column(String(64))
    anomaly_model_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(16), default="staging")
    is_active: Mapped[bool] = mapped_column(Boolean(create_constraint=True), default=False)
    __table_args__ = (
        UniqueConstraint("id", "source_id", name="uq_run_source_link"),
        CheckConstraint("status IN ('staging','complete','failed')", name="run_status"),
        CheckConstraint("NOT is_active OR status = 'complete'", name="active_run_complete"),
        CheckConstraint("length(forecast_model_hash)=64 AND length(anomaly_model_hash)=64", name="run_hashes"),
        Index("uq_one_active_run", "is_active", unique=True, sqlite_where=text("is_active = 1")),
    )


class AnalysisResultRow(Base):
    __tablename__ = "analysis_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int]
    reading_id: Mapped[int]
    source_id: Mapped[int]
    prediction: Mapped[float | None]
    anomaly_flag: Mapped[bool | None] = mapped_column(Boolean(create_constraint=True))
    anomaly_score: Mapped[float | None]
    severity: Mapped[str | None] = mapped_column(String(16))
    emission_factor_id: Mapped[int | None] = mapped_column(ForeignKey("emission_factors.id"))
    co2: Mapped[float | None]
    forecast_co2: Mapped[float | None]
    deviation: Mapped[float | None]
    __table_args__ = (
        ForeignKeyConstraint(["run_id", "source_id"], ["analysis_runs.id", "analysis_runs.source_id"]),
        ForeignKeyConstraint(["reading_id", "source_id"], ["readings.id", "readings.source_id"]),
        UniqueConstraint("run_id", "reading_id", name="uq_run_reading"),
        CheckConstraint("prediction >= 0", name="prediction_nonnegative"),
        CheckConstraint("anomaly_score BETWEEN 0 AND 100", name="score_range"),
        CheckConstraint("severity IN ('Normal','Medium','High','Critical')", name="result_severity"),
        CheckConstraint("co2 >= 0 AND forecast_co2 >= 0", name="result_co2_nonnegative"),
    )
