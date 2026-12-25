"""CSV mapping, validation and preparation before customer publication."""
import csv
import io
import re
from datetime import datetime

import pandas as pd
from pydantic import TypeAdapter, ValidationError

from backend.schemas.customer_ingestion import CsvUpload, IngestionPreview, MAX_INGESTION_ROWS
from backend.schemas.reading_analysis import ReadingInput, utc_datetime

IDENTITY = ["building_id", "meter", "timestamp"]
BUILDING_FIELDS = ["primary_use", "square_feet", "building_age", "site_id"]
WEATHER = ["air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr",
           "sea_level_pressure", "wind_direction", "wind_speed"]
FLAGS = [f"{name}_missing" for name in WEATHER if name != "precip_depth_1_hr"]
REQUIRED = IDENTITY + ["meter_reading", "primary_use", "square_feet", "building_age"]
FIELDS = {
    "readings": set(IDENTITY + ["meter_reading", "occupancy_rate"] + BUILDING_FIELDS + WEATHER + FLAGS),
    "buildings": {"building_id", *BUILDING_FIELDS},
    "weather": {"building_id", "timestamp", *WEATHER, *FLAGS},
}
ALIASES = {
    "building_number":"building_id", "building":"building_id", "building_code":"building_id",
    "energy_consumption":"meter_reading", "consumption":"meter_reading", "reading":"meter_reading",
    "kwh":"meter_reading", "date_and_time":"timestamp", "datetime":"timestamp", "date":"timestamp",
    "meter_type":"meter", "building_use":"primary_use", "area":"square_feet",
    "floor_area":"square_feet", "age":"building_age", "temperature":"air_temperature",
    "dew_point":"dew_temperature", "occupancy":"occupancy_rate",
}
METER_NAMES = {"electricity":0, "chilled_water":1, "chilledwater":1, "steam":2,
               "hot_water":3, "hotwater":3}
INPUT_ADAPTER = TypeAdapter(ReadingInput)
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class IngestionInvalid(ValueError):
    def __init__(self, preview: IngestionPreview):
        super().__init__("Customer data validation failed")
        self.preview = preview


def _normalize(text):
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _read_csv(text, kind, explicit, preview):
    try:
        reader = csv.reader(io.StringIO(text.lstrip("﻿")), strict=True)
        headers = [value.strip() for value in next(reader)]
        if not headers or any(not h for h in headers) or len(set(headers)) != len(headers):
            raise ValueError(f"{kind}: headers must be nonempty and unique")
        if set(explicit) - set(headers):
            raise ValueError(f"{kind}: mapping references an absent header")
        mapping = {}
        ignored = []
        for header in headers:
            key = _normalize(header)
            target = explicit.get(header, ALIASES.get(key, key))
            if target in FIELDS[kind]:
                if target in mapping.values():
                    raise ValueError(f"{kind}: multiple columns map to {target}")
                mapping[header] = target
            elif header in explicit and target:
                raise ValueError(f"{kind}: mapping has an unsupported target field")
            else:
                ignored.append(header)
        preview.mappings[kind] = mapping
        preview.ignored_columns[kind] = ignored
        rows = []
        for line in reader:
            if not any(value.strip() for value in line):
                continue
            if len(line) != len(headers):
                raise ValueError(f"{kind}: malformed CSV row {reader.line_num}")
            if len(rows) >= MAX_INGESTION_ROWS:
                raise ValueError(f"{kind}: maximum {MAX_INGESTION_ROWS} rows exceeded")
            rows.append([value.strip() or None for value in line])
        if not rows:
            raise ValueError(f"{kind}: CSV has no data rows")
        return pd.DataFrame(rows, columns=headers)[list(mapping)].rename(columns=mapping)
    except (csv.Error, StopIteration) as exc:
        raise ValueError(f"{kind}: invalid CSV format") from exc


def _identity(frame, kind, keys):
    missing = [key for key in keys if key not in frame]
    if missing:
        raise ValueError(f"{kind}: missing required columns {', '.join(missing)}")
    for index, value in frame["building_id"].items():
        if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
            raise ValueError(f"{kind} row {index+2}: building_id must use letters, numbers, dot, dash or underscore")
    if "timestamp" in keys:
        timestamps = []
        for index, value in frame["timestamp"].items():
            try:
                timestamps.append(utc_datetime(datetime.fromisoformat(value)).isoformat())
            except (TypeError, ValueError):
                raise ValueError(f"{kind} row {index+2}: timestamp must be an ISO date or timestamp") from None
        frame["timestamp"] = timestamps
    if "meter" in keys:
        meters = []
        for index, value in frame["meter"].items():
            try:
                number = METER_NAMES.get(_normalize(value))
                if number is None:
                    number = float(value)
                integer = int(number)
                if number != integer or integer not in (0, 1, 2, 3):
                    raise ValueError()
                meters.append(integer)
            except (AttributeError, TypeError, ValueError, OverflowError):
                raise ValueError(f"{kind} row {index+2}: meter must be 0–3 or a supported meter name") from None
        frame["meter"] = meters
    if frame.duplicated(keys).any():
        raise ValueError(f"{kind}: duplicate {'/'.join(keys)} identity")


def _join_context(readings, context, keys, kind):
    merged = readings.merge(context, on=keys, how="left", validate="many_to_one", suffixes=("", "__context"))
    for field in context.columns.difference(keys):
        right = f"{field}__context"
        if right not in merged:
            continue
        both = merged[field].notna() & merged[right].notna()
        if field == "primary_use":
            compatible = merged[field].eq(merged[right])
        else:
            compatible = pd.to_numeric(merged[field], errors="coerce").eq(
                         pd.to_numeric(merged[right], errors="coerce"))
        if (both & ~compatible).any():
            raise ValueError(f"{kind}: conflicting {field} values")
        merged[field] = merged[field].combine_first(merged[right])
        merged.drop(columns=right, inplace=True)
    return merged


def prepare_upload(upload: CsvUpload) -> tuple[IngestionPreview, list[ReadingInput]]:
    preview = IngestionPreview()
    try:
        frames = {}
        for kind, content in [("readings", upload.readings_csv), ("buildings", upload.buildings_csv),
                              ("weather", upload.weather_csv)]:
            if content is not None:
                frames[kind] = _read_csv(content, kind, upload.mappings.get(kind, {}), preview)
        readings = frames["readings"]
        preview.record_count = len(readings)
        preview.missing_fields = [field for field in IDENTITY + ["meter_reading"] if field not in readings]
        if preview.missing_fields:
            raise ValueError("Readings are missing required fields")
        _identity(readings, "readings", IDENTITY)
        if "buildings" in frames:
            _identity(frames["buildings"], "buildings", ["building_id"])
            readings = _join_context(readings, frames["buildings"], ["building_id"], "buildings")
        if "weather" in frames:
            _identity(frames["weather"], "weather", ["building_id", "timestamp"])
            readings = _join_context(readings, frames["weather"], ["building_id", "timestamp"], "weather")
        preview.missing_fields = [field for field in REQUIRED if field not in readings]
        if preview.missing_fields:
            raise ValueError("Building metadata fields are missing")
        for field in ["primary_use", "square_feet", "building_age"]:
            if readings[field].isna().any():
                preview.missing_fields.append(field)
        if preview.missing_fields:
            raise ValueError("Building metadata is incomplete for one or more readings")
        missing_context = []
        for field in WEATHER + ["occupancy_rate"]:
            if field not in readings:
                readings[field] = None
            if readings[field].isna().any():
                missing_context.append(field)
        for field in FLAGS:
            weather = field.removesuffix("_missing")
            if field not in readings:
                readings[field] = None
            readings[field] = readings[field].where(~readings[field].isna(), readings[weather].isna().astype(int))
            readings.loc[readings[weather].isna(), field] = 1
        if missing_context:
            preview.warnings.append("Missing context uses fitted model imputation: " + ", ".join(missing_context))
        if readings["meter_reading"].isna().any():
            preview.warnings.append("Missing actual readings remain unavailable; they are not converted to zero.")
        records = readings.astype(object).where(readings.notna(), None).to_dict("records")
        results = []
        for index, record in enumerate(records):
            try:
                results.append(INPUT_ADAPTER.validate_python(record))
            except ValidationError as exc:
                for issue in exc.errors(include_input=False, include_url=False):
                    preview.errors.append(f"readings row {index+2}: {'.'.join(map(str,issue['loc']))}: {issue['msg']}")
                if len(preview.errors) >= 20:
                    break
        if preview.errors:
            return preview, []
        metadata = {}
        observed = set()
        for row in results:
            static = (row.primary_use, row.square_feet, row.site_id)
            if row.building_id in metadata and metadata[row.building_id] != static:
                raise ValueError("Conflicting static building metadata across readings")
            metadata[row.building_id] = static
            if row.meter_reading is not None:
                observed.add((row.building_id, row.meter))
        groups = {(row.building_id,row.meter) for row in results}
        if observed != groups:
            raise ValueError("Every meter series needs at least one measured reading")
        preview.building_count = len(metadata)
        preview.meter_count = len(groups)
        preview.start = min(row.timestamp for row in results)
        preview.end = max(row.timestamp for row in results)
        preview.warnings.append("Forecasts use supplied historical context with available lags; customer accuracy is unverified.")
        preview.valid = True
        return preview, results
    except ValueError as exc:
        preview.errors.append(str(exc))
        return preview, []

def commit_upload(upload: CsvUpload, service):
    """Validate again, run pretrained analysis and atomically expose the complete snapshot."""
    import hashlib
    import json
    from sqlalchemy.orm import Session
    from backend.database.build_demo import publish_source, verified_hash
    from backend.database.connection import create_database_engine
    from backend.database.customer_storage import allocate_snapshot
    from backend.database.models import Base
    from backend.schemas.customer_ingestion import IngestionReceipt
    from backend.repositories.data_source_repository import DataSourceRepository
    from backend.repositories.reading_repository import ReadingRepository

    preview, rows = prepare_upload(upload)
    if not preview.valid:
        raise IngestionInvalid(preview)

    token, staging, final = allocate_snapshot()
    engine = None
    try:
        engine = create_database_engine(staging)
        Base.metadata.create_all(engine)
        content = json.dumps([row.model_dump(mode="json") for row in rows],
                             sort_keys=True, separators=(",", ":")).encode()
        with Session(engine, expire_on_commit=False) as session, session.begin():
            source = DataSourceRepository(session).register_source("customer_upload.csv", hashlib.sha256(content).hexdigest())
            ReadingRepository(session).add_readings(source.id, rows)
            run = publish_source(session, source.id, verified_hash("selection.json"),
                                 verified_hash("anomaly_selection.json"), service)
            run_id = run.id
        engine.dispose()
        engine = None
        staging.rename(final)
        return IngestionReceipt(dataset_token=token, source="customer_upload.csv",
                                record_count=preview.record_count, building_count=preview.building_count,
                                meter_count=preview.meter_count, run_id=run_id, warnings=preview.warnings)
    finally:
        if engine is not None:
            engine.dispose()
        for path in [staging, staging.with_name(staging.name + "-journal"),
                     staging.with_name(staging.name + "-wal"), staging.with_name(staging.name + "-shm")]:
            if path.is_file():
                path.unlink()
