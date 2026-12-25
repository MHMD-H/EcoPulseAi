"""Immutable source registration and lookup."""
from sqlalchemy import select
from sqlalchemy.orm import Session
from backend.database.connection import utc_now
from backend.schemas.repository_contracts import Hash
from backend.database.models import DataSource
from pydantic import TypeAdapter

HASH_ADAPTER = TypeAdapter(Hash)


class DataSourceRepository:
    def __init__(self, session: Session):
        self.session = session

    def register_source(self, name: str, sha256: str) -> DataSource:
        if not name or len(name) > 255:
            raise ValueError("Invalid source name")
        sha256 = HASH_ADAPTER.validate_python(sha256)
        existing = self.find_by_hash(sha256)
        if existing is not None:
            return existing
        source = DataSource(name=name, sha256=sha256, imported_at=utc_now(), record_count=0)
        self.session.add(source)
        self.session.flush()
        return source

    def get_source(self, source_id: int) -> DataSource | None:
        return self.session.get(DataSource, source_id)

    def find_by_hash(self, sha256: str) -> DataSource | None:
        return self.session.scalar(select(DataSource).where(DataSource.sha256 == sha256))
