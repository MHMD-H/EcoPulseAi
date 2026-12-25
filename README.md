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
backend/
  main.py             FastAPI application factory, CORS and error handling
  routes/
    analysis_routes.py           Compatibility and analytics endpoints
    customer_ingestion_routes.py Customer CSV preview and commit endpoints
  schemas/
    reading_analysis.py      Reading, forecast, summary and filter contracts
    customer_ingestion.py    CSV upload, preview and receipt contracts
    repository_contracts.py  Validated persistence inputs and import results
  adapters.py         Validated reading-to-DataFrame conversion
  services/
    analysis_service.py  Model orchestration and result alignment
    analytics_service.py Per-meter summaries and hourly coverage
    carbon_service.py    Carbon calculations and SQLite factor policy
    ingestion_service.py CSV mapping, validation and customer snapshot publication
  database/           SQLAlchemy tables, connection and Alembic migrations, offline import
  repositories/       Building, meter, source, reading, factor and analysis operations
    historical_repository.py Read-only published SQLite results
  request_limits.py   Bounded POST bodies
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
  carbonwise.db       Generated read-only historical snapshot
models/               Selected and candidate model artifacts plus selection.json
  legacy/             Original serialized models retained for comparison
reports/
  legacy/             Prior plots
  phase2/             Metrics, grouped metrics, plots and anomaly evaluation
tests/                ML and backend regression and API contract tests
docs/                 Technical review and findings
app.py                Compatibility entry point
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
uv sync --extra training --extra test --extra database
```

The original processed dataset, local model binaries and demo data are excluded from Git. Place the authorized data in the paths shown above and generate artifacts locally before deployment. Vercel includes the prepared database in its function bundle; Git-based builds need an authorized artifact preparation step because large/local data is excluded from Git.

## SQLite setup

From the project root, after installing the training and database extras:

```bash
python -m alembic upgrade head
python -m backend.database.build_demo
```

The build imports the existing data/samples/sample_real.json, creates a versioned analysis using the verified trained models, and activates the completed run atomically. Repeating the same import preserves readings and the unchanged active run. The generated data/carbonwise.db is intentionally local/ignored along with the sample and model binaries. Build it from authorized data before running the app or packaging it for deployment.

The seven tables are buildings, meters, data_sources, readings, emission_factors, analysis_runs and analysis_results. Readings use a source-scoped unique meter/timestamp key. SQLite stores UTC timestamps without an offset and the API restores UTC on reads. The repository resolves effective emission factors by half-open validity periods. Completed source readings and analysis results are immutable through the repositories.

Set CARBONWISE_DB_PATH to select an alternative database path before migration and import. The API opens SQLite in read-only mode; historical routes serve the active completed analysis without re-running inference. Missing/unpublished database snapshots return 503. Live POST analysis resolves the database's effective factors and does not persist requests. JSON is an offline import source. Regenerate the historical snapshot after changing models or source data.

## Usage

```bash
uvicorn backend.main:app --reload
```

Serve the existing frontend with a local static HTTP server (for example, `python -m http.server 8080`) and open http://localhost:8080. GET /run replays the existing historical electricity sample, and POST /run accepts readings for analysis. The original uvicorn app:app entry point remains supported. The API schema and interactive documentation are available at /openapi.json and /docs.

## Backend API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /run | Full historical dashboard response |
| POST | /run | Prediction, anomaly detection and carbon analysis |
| GET | /api/series | Filtered historical readings and forecasts |
| GET | /api/anomalies | Filtered flagged readings |
| GET | /api/summary | Per-building and per-meter totals, availability counts and hourly coverage |
| POST | /api/forecast | Forecast-only analysis of the supplied historical context and targets |

GET analytics routes accept optional building_id, meter, start and end query parameters. Timestamp bounds are UTC, with start inclusive and end exclusive. Filtering is applied after analysis so earlier readings remain available to the model.

Example: /api/series?building_id=32&meter=0&start=2016-12-01&end=2017-01-01

POST requests accept up to 10,000 readings and 8 MiB at the application boundary. Invalid identities, duplicates and invalid typed metadata return HTTP 422. A request exceeding the byte limit returns HTTP 413. The forecast endpoint accepts an omitted meter_reading for target rows. A measured zero remains zero, and a failed or unavailable analysis stage returns null fields. A missing or invalid historical source returns HTTP 503. Summary totals include available values only and expose their counts. A fully unavailable metric or anomaly count is null.

Local loopback origins are allowed for development. Same-origin hosted requests require no additional CORS configuration. Set CARBONWISE_ALLOWED_ORIGINS to a comma-separated list of exact external origins if needed. Serve the local dashboard over HTTP as shown above.

The historical repository is read-only and uses the published SQLite snapshot generated from the existing JSON sample. The typed dependency preserves the dashboard contract and permits substituting a temporary SQLite database for tests.

## Customer data ingestion (local MVP)

The dashboard always starts with the original historical demo in a new browser session. Open **Import company data**, choose a readings CSV (and optional buildings/weather files), preview or map headers, then click **Import and analyze**. A completed import selects only that customer's isolated SQLite snapshot. Reload retains the selection in the same browser session. Use **Use demo data** to return to the original sample; this does not delete the customer's stored snapshot.

Required readings columns:

| building_id | meter | timestamp | meter_reading | occupancy_rate (optional) |
| --- | --- | --- | --- | --- |
| A001 | 0 | 2020-01-01T00:00:00Z | 100 | 0.7 |
| A001 | electricity | 2020-01-01T01:00:00Z | 115 | 0.7 |

Required building metadata can be included in readings or a separate building CSV:

| building_id | primary_use | square_feet | building_age |
| --- | --- | --- | --- |
| A001 | Office | 5000 | 10 |

An optional weather CSV uses building_id and timestamp plus air_temperature, cloud_coverage, dew_temperature, precip_depth_1_hr, sea_level_pressure, wind_direction and wind_speed. Missing weather flags are derived automatically; missing numeric context uses the fitted model imputers with a warning. All energy readings must use the same kWh-equivalent units assumed in model training. Meter values may be 0–3 or electricity, chilled water, steam, hot water. Building identifiers accept letters, digits, dots, dashes and underscores; timestamps are ISO UTC or explicit offsets. Unknown headers can be mapped in the preview. Duplicate keys and inconsistent metadata are rejected; a measured zero is preserved.

| Endpoint | Contract |
| --- | --- |
| POST /api/ingestion/preview | JSON CSV strings plus optional source-header mappings; returns validation, mapping, counts and warnings without writes |
| POST /api/ingestion/commit | Same verified payload; returns opaque dataset capability and completed run/record counts |
| GET /run and GET analytics routes | Optional X-CarbonWise-Dataset capability header; absent uses the original demo |

Uploads are bounded to 50,000 rows per CSV and 8 MiB per request; the browser displays measured observations while blank actuals remain null in SQLite and API results. Each upload uses the verified pretrained models for historical prediction and anomaly analysis; no retraining or incremental appending. Accuracy on customer data and maximum-size throughput have not been validated.

Customer snapshots are stored under data/customer_databases/ by default (override CARBONWISE_CUSTOMER_DB_DIR). The source demo/database and trained artifacts are preserved. A staging database becomes accessible only after a complete successful transaction. Local customer snapshots are excluded from the deployment package. Vercel's read-only demo GET routes work with the prepared DB, but commits are disabled on Vercel; durable customer uploads need a writable persistent server. The opaque session capability is an MVP isolation mechanism; authenticated company accounts, retention and authorization are required for production.

## Training and testing

Run these commands from the repository root. Default training uses fixed seeded configurations. Optional Optuna tuning uses chronological folds only.

```bash
python -m ml.model_pipeline --trials 0
python -m ml.train_anomaly
python -m ml.model_pipeline --horizon-only
python -m pytest -q tests/test_ingestion.py tests/test_ml_pipeline.py tests/test_backend.py tests/test_repositories.py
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
