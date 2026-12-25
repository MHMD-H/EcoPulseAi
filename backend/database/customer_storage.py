"""Isolated on-disk immutable customer snapshots addressed by opaque capabilities."""
import os
import re
import secrets
from pathlib import Path
from backend.database.connection import DEFAULT_DB

TOKEN_PATTERN = re.compile(r"^[0-9a-f]{32}$")
DATASET_HEADER = "X-CarbonWise-Dataset"


def customer_directory() -> Path:
    return Path(os.getenv("CARBONWISE_CUSTOMER_DB_DIR", str(DEFAULT_DB.parent / "customer_databases"))).resolve()


def customer_path(token: str) -> Path:
    if not TOKEN_PATTERN.fullmatch(token):
        raise ValueError("Invalid customer dataset capability")
    return customer_directory() / f"{token}.db"


def allocate_snapshot() -> tuple[str, Path, Path]:
    if os.getenv("VERCEL") == "1":
        raise OSError("Customer data needs persistent storage; hosted demo has read-only storage")
    directory = customer_directory()
    directory.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)
    final = customer_path(token)
    staging = directory / f".{token}.db"
    if final.exists() or staging.exists():
        raise OSError("Unable to allocate a unique customer snapshot")
    return token, staging, final
