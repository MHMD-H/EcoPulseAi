"""Versioned factors with half-open validity periods."""
from datetime import datetime
from sqlalchemy import or_, select
from sqlalchemy.orm import Session
from backend.database.connection import utc_storage
from backend.schemas.repository_contracts import EmissionFactorCreate
from backend.database.models import EmissionFactor


class EmissionFactorRepository:
    def __init__(self, session: Session):
        self.session = session

    def list_factors(self, meter_type: int | None = None) -> list[EmissionFactor]:
        query = select(EmissionFactor).order_by(EmissionFactor.meter_type, EmissionFactor.valid_from)
        if meter_type is not None:
            query = query.where(EmissionFactor.meter_type == meter_type)
        return list(self.session.scalars(query))

    def add_factor(self, value: EmissionFactorCreate) -> EmissionFactor:
        fields = value.model_dump()
        for key in ("valid_from", "valid_to"):
            if fields[key] is not None:
                fields[key] = utc_storage(fields[key])
        start, end = fields["valid_from"], fields["valid_to"]
        for existing in self.list_factors(value.meter_type):
            if all(getattr(existing, key) == item for key, item in fields.items()):
                return existing
            overlaps = ((end is None or existing.valid_from is None or existing.valid_from < end) and
                        (start is None or existing.valid_to is None or start < existing.valid_to))
            if overlaps:
                raise ValueError("Overlapping emission factor validity period")
        row = EmissionFactor(**fields)
        self.session.add(row)
        self.session.flush()
        return row

    def get_factor(self, meter_type: int, timestamp: datetime) -> EmissionFactor | None:
        instant = utc_storage(timestamp)
        return self.session.scalar(select(EmissionFactor).where(
            EmissionFactor.meter_type == meter_type,
            or_(EmissionFactor.valid_from.is_(None), EmissionFactor.valid_from <= instant),
            or_(EmissionFactor.valid_to.is_(None), instant < EmissionFactor.valid_to)))

    def snapshot_lookup(self):
        """Resolve effective immutable factors without a query per reading."""
        by_meter = {}
        for factor in self.list_factors():
            by_meter.setdefault(factor.meter_type, []).append(factor)

        def lookup(meter_type, timestamp):
            instant = utc_storage(timestamp)
            return next((factor for factor in by_meter.get(meter_type, [])
                         if (factor.valid_from is None or factor.valid_from <= instant)
                         and (factor.valid_to is None or instant < factor.valid_to)), None)
        return lookup
