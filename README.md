# CarbonWise-AI

CarbonWise-AI is an AI-powered energy and carbon analytics project. It combines a browser dashboard with a Python API for energy consumption prediction, anomaly detection, carbon estimation, and operational reporting.

## Problem Statement

Energy usage data can be difficult to interpret across buildings, time periods, and operational contexts. This project is intended to help analyze consumption patterns, estimate carbon impact, detect unusual readings, and present insights through a dashboard interface.

## Main Features

- Energy consumption prediction pipeline.
- Anomaly detection for meter readings.
- Carbon emission and waste estimation.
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
.
├── api/
│   └── index.py
├── catboost_info/
├── docs/
├── anomaly_detection.py
├── app.py
├── app.js
├── carbon_engine.py
├── charts.js
├── data.js
├── index.html
├── model_pipeline.py
├── predict.py
├── prepare_sample.py
├── raw_data.py
├── style.css
├── train_anomaly.py
├── requirements.txt
├── pyproject.toml
├── vercel.json
└── README.md
```

See `REPOSITORY_STRUCTURE.md` for the repository organization audit and future cleanup recommendations.

## Installation

Create and activate a Python 3.12 environment, then install the listed runtime dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the FastAPI application locally:

```bash
uvicorn app:app --reload
```

The API exposes a POST endpoint:

```text
/run
```

Open `index.html` in a browser to view the dashboard interface.

## Dataset Information

The repository contains references to `DataDetox100%.csv`, sample input data, and generated sample JSON output. The project currently expects several data and model files at the repository root because those paths are referenced directly by scripts.

<!-- Add detailed dataset source, license, and preprocessing notes here. -->

## Model Information

The code references trained model files such as `best_model.pkl` and `anomaly_model.pkl`. Training and preparation scripts are present for model development and sample generation.

<!-- Add model training date, evaluation metrics, and intended usage constraints here. -->

## Screenshots

<!-- Add dashboard screenshots here. -->

## Demo

<!-- Add project demo link here. -->

## Results

<!-- Add verified model results and dashboard output examples here. -->

## Known Limitations

- Several runtime files are expected at the repository root because source files and deployment configuration reference those paths directly.
- Some generated artifacts and local deployment outputs are present in the working tree and should be reviewed before publishing.
- Dataset source, model metrics, and deployment demo details are not fully documented yet.

## Future Improvements

- Move data files into a `data/` structure after updating code paths safely.
- Move trained models into a `models/` directory after updating code paths safely.
- Move generated plots into `reports/` or `assets/` after updating references safely.
- Add verified screenshots and a live demo link.
- Document dataset provenance, model evaluation, and expected input schema.

## Author

<!-- Add author information here. -->

## License

<!-- Add license information here. -->
