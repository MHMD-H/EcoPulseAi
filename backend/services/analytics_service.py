"""Period filters and summaries over canonical analysis results."""
from collections import defaultdict
from datetime import datetime, timedelta
from math import fsum

from backend.schemas.reading_analysis import AnalysisResult, MeterSummary, ReadingFilter, SummaryResult


def _hour_floor(value: datetime) -> datetime:
    return value.replace(minute=0, second=0, microsecond=0)


def _hour_ceil(value: datetime) -> datetime:
    floor = _hour_floor(value)
    return floor if floor == value else floor + timedelta(hours=1)


def _available(rows, field):
    return [value for row in rows if (value := getattr(row, field)) is not None]


def _total(values):
    return fsum(values) if values else None


def summarize_results(rows: list[AnalysisResult], selection: ReadingFilter, source: str) -> SummaryResult:
    timestamps = [datetime.fromisoformat(row.timestamp) for row in rows]
    start = selection.start or (min(timestamps) if timestamps else None)
    end = selection.end or (_hour_floor(max(timestamps)) + timedelta(hours=1) if timestamps else None)
    first_hour = _hour_ceil(start) if start is not None else None
    expected = max(0, int((_hour_ceil(end) - first_hour).total_seconds() // 3600)) if first_hour and end else 0
    groups = defaultdict(list)
    for row in rows:
        groups[(row.building_id, row.meter)].append(row)

    summaries = []
    for (building_id, meter), readings in sorted(groups.items()):
        actual = _available(readings, "meter_reading")
        forecast = _available(readings, "prediction")
        anomaly = _available(readings, "anomaly_flag")
        carbon = _available(readings, "CO2")
        forecast_carbon = _available(readings, "forecast_CO2")
        observed_slots = {
            _hour_floor(datetime.fromisoformat(row.timestamp))
            for row in readings if row.meter_reading is not None
        }
        observed_hours = sum(first_hour <= slot < end for slot in observed_slots) if first_hour and end else 0
        summaries.append(MeterSummary(
            building_id=building_id, meter=meter, record_count=len(readings),
            observed_count=len(actual), predicted_count=len(forecast),
            anomaly_evaluated_count=len(anomaly), anomaly_count=sum(anomaly) if anomaly else None,
            co2_count=len(carbon), forecast_co2_count=len(forecast_carbon),
            expected_hours=expected, observed_hours=observed_hours,
            coverage_pct=100 * observed_hours / expected if expected else None,
            total_actual_reading=_total(actual), total_forecast_reading=_total(forecast),
            total_CO2=_total(carbon), total_forecast_CO2=_total(forecast_carbon)))
    return SummaryResult(source=source, start=start, end_exclusive=end, groups=summaries)
