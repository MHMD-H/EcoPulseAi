"""Read-only historical data source; replace via injection when storage changes."""
from pathlib import Path

from pydantic import ValidationError

from backend.schemas import ReadingInput, READING_BATCH_ADAPTER

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "samples" / "sample_real.json"


class RepositoryUnavailable(RuntimeError):
    pass


class JsonReadingRepository:
    def __init__(self, path: Path):
        self.path = Path(path)

    @property
    def source(self) -> str:
        return self.path.name

    def read(self) -> list[ReadingInput]:
        try:
            return READING_BATCH_ADAPTER.validate_json(self.path.read_bytes())
        except (OSError, ValidationError) as exc:
            raise RepositoryUnavailable("Historical readings unavailable") from exc


def get_repository() -> JsonReadingRepository:
    return JsonReadingRepository(SAMPLE_PATH)
