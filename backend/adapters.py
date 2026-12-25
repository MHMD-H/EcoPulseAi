"""Convert validated HTTP or repository readings to the existing ML frame."""
import numpy as np
import pandas as pd

from backend.schemas.reading_analysis import ReadingInput

READING_KEY = ["timestamp", "building_id", "meter"]


class InvalidReadings(ValueError):
    def __init__(self, message: str, rejected_rows: int):
        super().__init__(message)
        self.rejected_rows = rejected_rows


def to_reading_frame(readings: list[ReadingInput]) -> pd.DataFrame:
    df = pd.DataFrame([row.model_dump(exclude_unset=True) for row in readings])
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    duplicates = df.duplicated(READING_KEY, keep=False)
    if duplicates.any():
        raise InvalidReadings("Duplicate reading key", int(duplicates.sum()))
    if "meter_reading" not in df:
        df["meter_reading"] = np.nan
    for column in df.columns.difference(["timestamp", "building_id", "meter", "primary_use"]):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if "primary_use" in df:
        df["primary_use"] = df["primary_use"].where(df["primary_use"].notna(), np.nan)
    return df
