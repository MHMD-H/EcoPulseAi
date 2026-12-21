"""Train and evaluate the detector on chronological multi-building data."""
from pathlib import Path
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from ml.anomaly_detection import fit_anomaly_detector, _feature_frame, ANOMALY_FEATURES
from ml.model_pipeline import DATA_PATH, MODEL_DIR, REPORT_DIR, load_data, split_data


def synthetic_evaluation(model, test, legacy=False):
    # Reference rows are unverified observations, not confirmed normal labels.
    reference = test[test["meter_reading"] > 0].sample(n=min(2000, (test["meter_reading"] > 0).sum()), random_state=42)
    injected = reference.copy()
    injected["meter_reading"] *= 10
    pair = pd.concat([reference, injected], ignore_index=True)
    X = pair.reindex(columns=model.feature_names_in_) if legacy else _feature_frame(pair)
    flags = model.decision_function(X) < 0
    labels = np.r_[np.zeros(len(reference)), np.ones(len(injected))]
    precision, recall, f1, _ = precision_recall_fscore_support(labels, flags, average="binary", zero_division=0)
    observed = test.reindex(columns=model.feature_names_in_) if legacy else _feature_frame(test)
    return {"synthetic_pairs": len(reference), "precision": float(precision), "recall": float(recall),
            "F1": float(f1), "reference_flag_rate": float(flags[:len(reference)].mean()),
            "observed_flag_rate": float((model.decision_function(observed) < 0).mean())}


def main(path=DATA_PATH, model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    data = load_data(path)
    train, test = split_data(data)
    # Keep chronological training independent of the observed test period.
    model = fit_anomaly_detector(train)
    metrics = {"current": synthetic_evaluation(model, test)}
    legacy = Path(model_dir) / "legacy" / "anomaly_model.pkl"
    if legacy.is_file():
        metrics["legacy"] = synthetic_evaluation(joblib.load(legacy), test, legacy=True)
    artifact = Path(model_dir) / "anomaly_model.pkl"
    joblib.dump(model, artifact, compress=3)
    manifest = {
        "artifact": artifact.name,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "features": ANOMALY_FEATURES, "train_rows": len(train),
        "train_buildings": int(train["building_id"].nunique()),
        "test_rows": len(test), "test_buildings": int(test["building_id"].nunique()),
        "train_end": str(train.timestamp.max()), "test_start": str(test.timestamp.min()),
        "metrics": metrics,
        "limitations": "Synthetic positive = 10x observed nonzero consumption; original reference rows "
                       "are not verified normal. Metrics are a controlled stress test, not real-world accuracy. "
                       "Cleaned data may omit or clip real anomalies."
    }
    (Path(model_dir) / "anomaly_selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    (Path(report_dir) / "anomaly_metrics.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    main()
