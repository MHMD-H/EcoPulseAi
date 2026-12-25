"""Readings and chronological context in the canonical API representation."""
from datetime import datetime
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from backend.database.connection import utc_read, utc_storage
from backend.schemas.repository_contracts import BuildingCreate, MeterCreate, ImportResult
from backend.database.models import Building, DataSource, Meter, Reading, AnalysisRun
from backend.repositories.building_repository import BuildingRepository
from backend.schemas.reading_analysis import ReadingInput, ReadingFilter

READING_FIELDS = [c.name for c in Reading.__table__.columns
                  if c.name not in {"id", "source_id", "meter_id", "timestamp"}]


def to_input(reading: Reading, meter: Meter, building: Building) -> ReadingInput:
    return ReadingInput(timestamp=utc_read(reading.timestamp), building_id=building.id,
                        meter=meter.meter_type, primary_use=building.primary_use,
                        square_feet=building.square_feet, site_id=building.site_id,
                        **{field: getattr(reading, field) for field in READING_FIELDS})


def reading_query(source_id: int, selection: ReadingFilter):
    query = (select(Reading, Meter, Building).join(Meter, Reading.meter_id == Meter.id)
             .join(Building, Meter.building_id == Building.id).where(Reading.source_id == source_id))
    if selection.building_id is not None:
        query = query.where(Meter.building_id == selection.building_id)
    if selection.meter is not None:
        query = query.where(Meter.meter_type == selection.meter)
    if selection.start is not None:
        query = query.where(Reading.timestamp >= utc_storage(selection.start))
    if selection.end is not None:
        query = query.where(Reading.timestamp < utc_storage(selection.end))
    return query


class ReadingRepository:
    def __init__(self, session: Session):
        self.session = session

    def add_readings(self, source_id: int, readings: list[ReadingInput]) -> ImportResult:
        source = self.session.get(DataSource, source_id)
        if source is None:
            raise ValueError("Unknown source")
        # Published source history is immutable; identical imports remain harmless.
        complete = self.session.scalar(select(AnalysisRun.id).where(
            AnalysisRun.source_id == source_id, AnalysisRun.status == "complete").limit(1))
        existing = {(r.meter_id, r.timestamp): r for r in self.session.scalars(
            select(Reading).where(Reading.source_id == source_id))}
        buildings = BuildingRepository(self.session)
        metadata, meters, seen = {}, {}, set()
        inserted = unchanged = 0
        for value in readings:
            previous = metadata.get(value.building_id)
            existing_building = buildings.get_building(value.building_id) if previous is None else None
            name = previous.name if previous is not None else (existing_building.name if existing_building else None)
            building_data = BuildingCreate(id=value.building_id, name=name, primary_use=value.primary_use,
                                           square_feet=value.square_feet, site_id=value.site_id)
            if previous is not None and previous != building_data:
                raise ValueError("Conflicting static building metadata in batch")
            if previous is None:
                buildings.create_building(building_data)
                metadata[value.building_id] = building_data
            identity = (value.building_id, value.meter)
            if identity not in meters:
                meters[identity] = buildings.add_meter(MeterCreate(
                    building_id=value.building_id, meter_type=value.meter,
                    unit="kWh" if value.meter in range(4) else "unknown"))
            meter = meters[identity]
            timestamp = utc_storage(value.timestamp)
            key = (meter.id, timestamp)
            if key in seen:
                raise ValueError("Duplicate reading key in import batch")
            seen.add(key)
            fields = {field: getattr(value, field) for field in READING_FIELDS}
            if key in existing:
                if any(getattr(existing[key], field) != item for field, item in fields.items()):
                    raise ValueError("Conflicting reading identity")
                unchanged += 1
                continue
            if complete is not None:
                raise ValueError("Cannot alter a published source")
            self.session.add(Reading(source_id=source_id, meter_id=meter.id, timestamp=timestamp, **fields))
            inserted += 1
        self.session.flush()
        source.record_count = self.count_readings(source_id, ReadingFilter())
        self.session.flush()
        return ImportResult(source_id=source_id, inserted=inserted, unchanged=unchanged)

    def get_reading(self, source_id: int, meter_id: int, timestamp: datetime) -> ReadingInput | None:
        query = reading_query(source_id, ReadingFilter()).where(
            Reading.meter_id == meter_id, Reading.timestamp == utc_storage(timestamp))
        row = self.session.execute(query).one_or_none()
        return to_input(*row) if row else None

    def get_history(self, source_id: int, meter_id: int, start: datetime | None, end: datetime | None) -> list[ReadingInput]:
        query = reading_query(source_id, ReadingFilter(start=start, end=end)).where(Reading.meter_id == meter_id)
        return [to_input(*row) for row in self.session.execute(query.order_by(Reading.timestamp))]

    def list_readings(self, source_id: int, selection: ReadingFilter | None = None) -> list[ReadingInput]:
        query = reading_query(source_id, selection or ReadingFilter())
        return [to_input(*row) for row in self.session.execute(query.order_by(Reading.timestamp, Reading.id))]

    def count_readings(self, source_id: int, selection: ReadingFilter | None = None) -> int:
        query = reading_query(source_id, selection or ReadingFilter())
        return self.session.scalar(select(func.count()).select_from(query.subquery()))
