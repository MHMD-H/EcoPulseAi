"""SQLite engine and canonical UTC conversion."""
import os
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "carbonwise.db"


def database_path() -> Path:
    return Path(os.getenv("CARBONWISE_DB_PATH", str(DEFAULT_DB))).resolve()


def utc_storage(value: datetime) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def utc_read(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc)


def utc_now() -> datetime:
    return utc_storage(datetime.now(timezone.utc))


def create_database_engine(path: Path, read_only: bool = False):
    path = Path(path).resolve()
    url = (URL.create("sqlite", database=path.as_uri(), query={"mode":"ro","uri":"true"})
           if read_only else URL.create("sqlite", database=str(path)))
    engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def configure(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        if read_only:
            cursor.execute("PRAGMA query_only=ON")
        cursor.close()
    return engine
