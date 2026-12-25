# Repository Structure Report — Phase 5

| Location | Responsibility |
|---|---|
| backend/schemas/reading_analysis.py | Reading input, forecasts, filters and analysis summaries |
| backend/schemas/customer_ingestion.py | Customer CSV upload, preview and receipt contracts |
| backend/schemas/repository_contracts.py | Repository creation inputs and import results |
| backend/routes/analysis_routes.py | Legacy /run and dedicated analytics endpoints |
| backend/routes/customer_ingestion_routes.py | Customer CSV preview and commit endpoints |
| backend/services/ingestion_service.py | Alias/column mapping, CSV validation, context joins and transactional customer publication |
| backend/database/customer_storage.py | Opaque dataset capabilities and local snapshot paths |
| backend/repositories/historical_repository.py | Select original demo or customer snapshot read-only |
| ingestion.js | Dashboard upload, preview, mapping and reset |
| data/customer_databases/ | Ignored local private snapshots |
| tests/test_ingestion.py | Ingestion, isolation, publication and HTTP tests |

The existing source and trained model files remain unchanged. The dashboard's default is the original data/carbonwise.db. A successful upload selects a separate customer SQLite database only for its session. Vercel packages the demo database and excludes customer snapshots.

## Prior structure (historical)


| Location | Responsibility |
|---|---|
| backend/repositories/historical_repository.py | Published SQLite snapshot, read-only request dependency |
| backend/repositories/ | SQLAlchemy reading, building, source, factor and result operations |
| backend/services/analysis_service.py | ML orchestration, forecast service and identity-safe stage alignment |
| backend/services/analytics_service.py | Period summaries, counts and coverage |
| backend/services/carbon_service.py | Carbon calculations and live SQLite emission factor lookup |
| backend/database/ | SQLAlchemy schema, connection, migrations and offline import/publication |
| backend/routes.py | Existing HTTP contract and direct historical repository queries |

JSON source files are retained for the offline import and model workflows. The runtime uses SQLite for historical data and emission factors. The deployment bundle includes the prepared database and model artifacts; the offline JSON sample is excluded.

## Phase 4 structure (historical)


| Location | Responsibility |
|---|---|
| backend/database/models.py | Seven SQLAlchemy domain tables and relational constraints |
| backend/database/connection.py | SQLite engine, UTC conversion, read-only sessions |
| backend/database/contracts.py | Typed database inputs and import receipts |
| backend/database/migrations/ | Alembic schema revision |
| backend/database/build_demo.py | Transactional import, model verification and snapshot publication |
| backend/repositories/ | Five focused repository modules |
| backend/repository.py | FastAPI historical data adapter, SQLite default and explicit JSON option |
| data/carbonwise.db | Generated historical SQLite snapshot |
| tests/test_repositories.py | Migration, table, repository, publication and API integration tests |
| alembic.ini | Migration configuration |

The original data and model files remain unchanged. The generated database contains one active run with 5,455 readings and results. Vercel bundles it for read-only use. Source acquisition, model training and publication remain local operations.

## Phase 3 structure (historical)


## Current backend organization

| Location | Responsibility |
|---|---|
| backend/main.py | FastAPI application factory, CORS and exception handlers |
| backend/routes.py | Legacy /run and dedicated analytics endpoints |
| backend/schemas.py | Pydantic requests, responses and query parameters |
| backend/adapters.py | Validated readings to DataFrame and canonical identity checks |
| backend/services.py | Shared analysis facade, injected ML/carbon operations and exact key alignment |
| backend/repository.py | Read-only JSON repository and source contract |
| backend/analytics.py | UTC period filtering, availability and per-meter coverage/totals |
| backend/carbon_engine.py | Existing carbon calculation and optional intensity metrics |
| backend/request_limits.py | POST body size limit |
| app.py | Compatibility re-export for uvicorn app:app |
| api/index.py | Vercel entry point importing the canonical backend |
| tests/test_backend.py | Backend contract, validation, dependency and integration tests |

The model and data folders from Phase 2 remain in place. The root dashboard files keep the existing /run contract. New analytics routes use the same calculation service and historical source. Persistent storage is a separate phase.

## Phase 2 structure (historical)


The following is the current ML structure. The original audit is retained below as a historical snapshot.

| Location | Responsibility |
|---|---|
| ml/raw_data.py | Shared causal feature generation and raw cleaning |
| ml/models.py | Strategy registry, factory, baselines and common pipeline |
| ml/model_pipeline.py | Temporal splits, optional tuning, model selection and metrics |
| ml/predict.py | Artifact verification and serving predictions |
| ml/anomaly_detection.py, ml/train_anomaly.py | Detection and chronological detector training |
| ml/prepare_sample.py | Reproducible historical demo preparation |
| data/processed/ | Existing source CSV |
| data/samples/ | Existing demo and local sample |
| data/raw/ | Place original raw CSVs here when available |
| models/ | Current selected and candidate models, selection manifest |
| models/legacy/ | Preserved original model binaries |
| reports/legacy/ | Preserved original plots |
| reports/phase2/ | Evaluation results, grouped metrics and new plots |
| tests/ | Executable regression and API contract tests |

The root application and JavaScript files retain their existing interfaces. Vercel includes only the current runtime model artifacts, selection manifest and demo sample. Removed generated Python cache files, CatBoost diagnostics and one byte-identical duplicate of the selected model. Existing local project/tooling directories and the nested Git repository were preserved.

## Historical audit (before Phase 2)

## Repository Classification

Portfolio project.

The repository contains a user-facing dashboard, Python API, trained model artifacts, data preparation scripts, model training scripts, and deployment configuration. It is close to portfolio-ready, but several runtime files remain coupled to root-level paths.

## Current Folder Structure

```text
.
├── .agents/
├── .git/
├── .vercel/
├── api/
│   └── index.py
├── CarbonWise-AI/
├── catboost_info/
├── _uv/
├── __pycache__/
├── anomaly_detection.py
├── anomaly_model.pkl
├── app.js
├── app.py
├── best_model.pkl
├── carbon_engine.py
├── cat.pkl
├── charts.js
├── data.js
├── DataDetox100%.csv
├── error_hour.png
├── error_month.png
├── feature_importance.png
├── index.html
├── model_pipeline.py
├── predict.py
├── prepare_sample.py
├── pyproject.toml
├── raw_data.py
├── README.md
├── requirements.txt
├── rf.pkl
├── sample_input.csv
├── sample_real.json
├── style.css
├── train_anomaly.py
├── uv.lock
├── vercel.json
└── xgb.pkl
```

## Organizational Issues Found

- The README was too brief for a portfolio project.
- Runtime data, sample data, model files, generated plots, source files, deployment files, and generated artifacts are mixed at the repository root.
- A nested `CarbonWise-AI/` directory appears to contain only a nested `.git` directory.
- Generated Python cache files are tracked or modified in the working tree.
- Local Vercel output and environment-related files exist in the working tree.
- Model and data files are large and should be reviewed for repository size, reproducibility, and licensing before publication.

## Files Moved

No files were moved.

## Folders Created

- `docs/`

## Files Renamed

No files were renamed.

## Files Intentionally Not Moved

- `DataDetox100%.csv`: referenced by `model_pipeline.py` and `prepare_sample.py`.
- `sample_input.csv`: referenced by `predict.py` and `train_anomaly.py`.
- `sample_real.json`: referenced by deployment exclusions in `vercel.json`.
- `best_model.pkl`: referenced by `predict.py` and included by `vercel.json`.
- `anomaly_model.pkl`: referenced by `anomaly_detection.py` and included by `vercel.json`.
- `rf.pkl`, `cat.pkl`, `xgb.pkl`: referenced by training workflow output names and deployment exclusions in `vercel.json`.
- `feature_importance.png`, `error_hour.png`, `error_month.png`: generated by `model_pipeline.py` and excluded by `vercel.json`.
- `catboost_info/`: generated training information and excluded by `vercel.json`.
- `__pycache__/`: generated Python cache files currently present in the working tree.
- `.vercel/`: local deployment/build output currently present in the working tree.
- `_uv/`: local tooling artifact currently present in the working tree.
- `CarbonWise-AI/`: nested Git directory; moving or deleting it could affect local repository metadata outside the project scope.

## Path Dependencies Discovered

- `anomaly_detection.py` expects `anomaly_model.pkl` at the repository root.
- `carbon_engine.py` reads `data.csv` and writes `carbon_data.csv`, `co2_per_building.csv`, and `co2_trend.csv` at the repository root.
- `model_pipeline.py` expects `DataDetox100%.csv` at the repository root and writes `rf.pkl`, `xgb.pkl`, `cat.pkl`, `feature_importance.png`, `error_hour.png`, `error_month.png`, and `best_model.pkl`.
- `predict.py` expects `best_model.pkl` and `sample_input.csv` at the repository root.
- `prepare_sample.py` expects `DataDetox100%.csv` and writes `sample_input.csv` and `sample_real.json`.
- `raw_data.py` expects `train.csv`, `weather_train.csv`, `building_metadata.csv`, and writes `clean_data_final.csv`; it also writes EDA plot files under a plots directory.
- `train_anomaly.py` expects `sample_input.csv` and writes `anomaly_model.pkl`.
- `vercel.json` includes root-level `best_model.pkl` and `anomaly_model.pkl`, and excludes several root-level datasets, models, plots, caches, and generated directories.

## Recommended Future Organization

```text
.
├── api/
├── assets/
│   └── screenshots/
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
├── docs/
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── api/
│   ├── frontend/
│   └── pipelines/
└── tests/
```

Only apply this structure after updating and validating every source, configuration, deployment, and documentation path reference.

## Missing Documentation

- Dataset source, license, and preprocessing notes.
- Model training date and evaluation metrics.
- API request and response schema for `/run`.
- Dashboard screenshots.
- Live demo or deployment URL.
- License.
- Author information.
- Clear setup instructions for model-training dependencies not listed in `requirements.txt`.

## Portfolio Readiness Notes

- The dashboard and API give the project a strong portfolio foundation.
- The README now provides a clearer entry point.
- Path-coupled artifacts should remain in place until a dedicated code/config update can safely move them.
- Before publishing widely, review large data/model files, generated folders, local environment files, and nested Git metadata.
- Portfolio readiness score: 7/10.
