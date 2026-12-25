"""Service layer for the existing prediction, anomaly and carbon pipeline."""
import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from backend.adapters import READING_KEY, to_reading_frame
from backend.schemas.reading_analysis import AnalysisResult, ForecastResult, ReadingInput
from backend.services.carbon_service import calculate_live_carbon as carbon_pipeline
from ml.anomaly_detection import detect_anomalies

logger = logging.getLogger(__name__)

ANOMALY_FIELDS = ["anomaly_flag", "anomaly_score", "severity"]
CARBON_FIELDS = ["CO2", "forecast_CO2", "emission_factor"]


def attach_results(frame: pd.DataFrame, result: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """Join in input order and reject incomplete, duplicate or foreign identities."""
    if len(result) != len(frame):
        raise ValueError("Stage output row count differs from input")
    values = result[READING_KEY + fields].copy()
    values["timestamp"] = pd.to_datetime(values["timestamp"], utc=True, errors="raise")
    values["building_id"] = values["building_id"].astype(str)
    values["meter"] = pd.to_numeric(values["meter"], errors="raise")

    for field in fields:
        if field == "severity":
            if not values[field].dropna().isin(["Normal", "Medium", "High", "Critical"]).all():
                raise ValueError("Invalid severity from analysis stage")
            continue
        raw = values[field]
        number = pd.to_numeric(raw, errors="coerce")
        if (raw.notna() & ~np.isfinite(number)).any():
            raise ValueError("Analysis stage returned a nonfinite value")
        if field in ["prediction", *CARBON_FIELDS] and (number.dropna() < 0).any():
            raise ValueError("Negative consumption or emissions from analysis stage")
        if field == "anomaly_flag" and not number.dropna().isin([0, 1]).all():
            raise ValueError("Invalid anomaly flag")
        if field == "anomaly_score" and not number.dropna().between(0, 1).all():
            raise ValueError("Invalid anomaly score")
        values[field] = number

    joined = frame.merge(values, on=READING_KEY, how="left", sort=False,
                         validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Analysis stage returned unexpected reading identities")
    return joined.drop(columns="_merge")


class AnalysisService:
    """Coordinate existing analysis functions with one shared result-alignment rule."""

    def __init__(self, predictor: Callable, anomaly_detector: Callable, carbon_calculator: Callable):
        self.predictor = predictor
        self.anomaly_detector = anomaly_detector
        self.carbon_calculator = carbon_calculator

    def _run_stage(self, frame, operation, fields, name):
        try:
            return attach_results(frame, operation(frame.copy()), fields)
        except Exception:
            logger.warning("%s unavailable for %d readings", name, len(frame), exc_info=True)
            frame[fields] = np.nan
            return frame

    def prediction_frame(self, readings: list[ReadingInput]) -> pd.DataFrame:
        frame = to_reading_frame(readings)
        if frame.empty:
            return frame
        return self._run_stage(frame, self.predictor, ["prediction"], "Prediction")

    def analyze(self, readings: list[ReadingInput]) -> list[AnalysisResult]:
        frame = self.prediction_frame(readings)
        if frame.empty:
            return []
        frame = self._run_stage(frame, self.anomaly_detector, ANOMALY_FIELDS, "Anomaly detection")
        frame["anomaly_score"] = (frame["anomaly_score"] * 100).round(2)
        frame.loc[frame["meter_reading"].isna(), ANOMALY_FIELDS] = np.nan
        frame = self._run_stage(frame, lambda data: self.carbon_calculator(data)[0],
                                CARBON_FIELDS, "Carbon calculation")
        frame["deviation"] = (frame["meter_reading"] - frame["prediction"]).round(4)
        return serialize_results(frame, AnalysisResult)

    def forecast(self, readings: list[ReadingInput]) -> list[ForecastResult]:
        frame = self.prediction_frame(readings)
        if frame.empty:
            return []
        return serialize_results(frame, ForecastResult)


def serialize_results(frame, schema):
    frame = frame.reindex(columns=list(schema.model_fields)).copy()
    frame["timestamp"] = frame["timestamp"].map(lambda ts: ts.isoformat().replace("+00:00", "Z"))
    result = frame.astype(object)
    records = result.where(result.notna(), None).to_dict(orient="records")
    return [schema.model_validate(record) for record in records]


def predict(frame):
    # Delay loading the verified forecasting artifact until the prediction stage.
    from ml.predict import predict as model_predict
    return model_predict(frame)


def get_analysis_service() -> AnalysisService:
    return AnalysisService(predict, detect_anomalies, carbon_pipeline)
