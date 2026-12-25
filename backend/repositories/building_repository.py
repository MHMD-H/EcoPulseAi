"""Building and logical meter operations."""
from sqlalchemy import select
from sqlalchemy.orm import Session
from backend.schemas.repository_contracts import BuildingCreate, MeterCreate
from backend.database.models import Building, Meter


class BuildingRepository:
    def __init__(self, session: Session):
        self.session = session

    def create_building(self, data: BuildingCreate) -> Building:
        existing = self.get_building(data.id)
        if existing is not None:
            if any(getattr(existing, key) != value for key, value in data.model_dump().items()):
                raise ValueError(f"Conflicting building metadata: {data.id}")
            return existing
        row = Building(**data.model_dump())
        self.session.add(row)
        self.session.flush()
        return row

    def get_building(self, building_id: str) -> Building | None:
        return self.session.get(Building, building_id)

    def list_buildings(self, primary_use: str | None = None) -> list[Building]:
        query = select(Building).order_by(Building.id)
        if primary_use is not None:
            query = query.where(Building.primary_use == primary_use)
        return list(self.session.scalars(query))

    def get_meters(self, building_id: str) -> list[Meter]:
        return list(self.session.scalars(select(Meter).where(Meter.building_id == building_id).order_by(Meter.meter_type)))

    def add_meter(self, data: MeterCreate) -> Meter:
        existing = self.session.scalar(select(Meter).where(
            Meter.building_id == data.building_id, Meter.meter_type == data.meter_type))
        if existing is not None:
            if existing.unit != data.unit:
                raise ValueError("Conflicting meter unit")
            return existing
        row = Meter(**data.model_dump())
        self.session.add(row)
        self.session.flush()
        return row
