# CarbonWise-AI

CarbonWise-AI is an AI-powered energy and carbon analytics project. It combines a browser dashboard with a Python API for energy consumption prediction, anomaly detection, carbon estimation, and operational reporting.

## Problem Statement

Energy usage data can be difficult to interpret across buildings, time periods, and operational contexts. This project is intended to help analyze consumption patterns, estimate carbon impact, detect unusual readings, and present insights through a dashboard interface.

## Main Features

- Energy consumption prediction pipeline.
- Anomaly detection for meter readings.
- Carbon emission estimation and signed consumption deviations.
- Browser-based dashboard for KPIs, time series, CO2 analytics, anomalies, recommendations, and data quality.
- FastAPI endpoint exposed through `/run`.
- Vercel deployment configuration for routing static assets and the Python API.

## Tech Stack

- Python 3.12
- FastAPI
- Uvicorn
- pandas
- NumPy
- scikit-learn
- joblib
- HTML
- CSS
- JavaScript
- Vercel configuration

Additional model-training files in the repository reference CatBoost, XGBoost, Optuna, Matplotlib, and Seaborn.

## Project Structure

```text
api/                  Vercel entry point
ml/                   Shared data preparation, model strategies, training and inference
  raw_data.py         Raw cleaning and common chronological features
  models.py           Strategy registry, factory, baseline and target transformation
  model_pipeline.py   Training, validation, model selection and evaluation
  predict.py          Verified artifact loading and forecasting
  anomaly_detection.py
  train_anomaly.py
  prepare_sample.py
data/
  raw/                Original source CSVs when available
  processed/          DataDetox100%.csv
  samples/            Local sample and historical dashboard data
models/               Selected and candidate model artifacts plus selection.json
  legacy/             Original serialized models retained for comparison
reports/
  legacy/             Prior plots
  phase2/             Metrics, grouped metrics, plots and anomaly evaluation
tests/                ML regression and API contract tests
docs/                 Technical review and findings
app.py                FastAPI
index.html            Dashboard
```

See [REPOSITORY_STRUCTURE.md](REPOSITORY_STRUCTURE.md) for path details.

## Installation

Use Python 3.12. Runtime installation:

```bash
pip install -r requirements.txt
```

For training and tests:

```bash
uv sync --extra training --extra test
```

The original processed dataset, local model binaries and demo data are excluded from Git. Place the authorized data in the paths shown above and generate artifacts locally before deployment.

## Usage

```bash
uvicorn app:app --reload
```

Serve the existing frontend with a local static HTTP server (for example, `python -m http.server 8080`) and open http://localhost:8080. GET /run replays the existing historical electricity sample, and POST /run accepts readings for analysis.

## Training and testing

Run these commands from the repository root. Default training uses fixed seeded configurations. Optional Optuna tuning uses chronological folds only.

```bash
python -m ml.model_pipeline --trials 0
python -m ml.train_anomaly
python -m ml.model_pipeline --horizon-only
python -m pytest -q tests/test_ml_pipeline.py
```

If raw meter, weather and building CSVs are available under data/raw/, `python -m ml.raw_data` prepares a cleaned dataset with observed zeros and spikes preserved. `python -m ml.prepare_sample` regenerates the demo files from the configured processed dataset.

The trained model is chosen by validation MAE before test evaluation. models/selection.json records its schema, configuration, versions, hashes and metrics. The API loads the selected artifact from the manifest. The current selected Random Forest requires only the runtime dependencies. Before deploying a future XGBoost or CatBoost winner, include that model library in the deployment runtime and recheck the build. Results use retrospective one-hour-ahead prediction with earlier readings available. The separate day-horizon experiment recursively uses forecast rather than observed future readings.

## Screenshots

<!-- Add dashboard screenshots here. -->

## Demo

<!-- Add project demo link here. -->

## Results

The Phase 2 models were trained on 280,654 records and validated on 99,365 records. The held-out historical replay has 99,056 records. Random Forest achieved test R² 0.94973 and MAE 29.93; the previous-reading baseline achieved MAE 28.68.

- [Regression results](reports/phase2/metrics.csv)
- [Per-meter and building results](reports/phase2/grouped_metrics.csv)
- [Anomaly stress test](reports/phase2/anomaly_metrics.json)
- [Recursive day-horizon results](reports/phase2/horizon_24h_metrics.csv)

The 24-hour endpoint replay across two held-out days favored the previous-day baseline (MAE 51.43 versus 64.78 for Random Forest). It is a limited experiment with historical context available.

The anomaly detector achieved F1 0.711 on an injected 10x-consumption stress test. Reference readings are not verified normal, so this is a synthetic metric.

## Known Limitations

- The locally available processed dataset was previously clipped and had some zero streaks removed; raw observations are not available to reverse that preprocessing.
- The test period overlaps the earlier project review. It is retrospectively held out from Phase 2 selection, not a fresh independent dataset.
- Weather and operating context at target time are known in the historical replay. Future forecast weather was not available for prospective validation.
- The dashboard uses 5,455 historical electricity readings for building 32. Emissions factors are illustrative and documented in the interface.
- Confirm dataset provenance and permission before publicly distributing data files.

## Author

<!-- Add author information here. -->

## License

<!-- Add license information here. -->
