# Credit Risk XAI – MLOps Pipeline

An end-to-end MLOps project for explainable credit default risk prediction using Machine Learning, SHAP, MLflow, FastAPI, Docker and data drift monitoring.

[![CI Pipeline](https://github.com/HAFSA-ZH/credit-risk-xai-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/HAFSA-ZH/credit-risk-xai-mlops/actions/workflows/ci.yml)

## Project Overview

This project develops a machine learning pipeline to predict credit default risk using the UCI German Credit dataset.

The objective is not only to produce predictions, but also to explain model decisions and monitor changes in data and explanations over time.

## Architecture

- **Data:** UCI German Credit Dataset
- **Preprocessing:** Pandas, Scikit-learn
- **Models:** XGBoost and LightGBM
- **Hyperparameter optimization:** Optuna
- **Experiment tracking and model registry:** MLflow
- **Explainability:** SHAP
- **API:** FastAPI
- **Monitoring:** Population Stability Index (PSI)
- **Containerization:** Docker
- **Testing:** Pytest
- **CI:** GitHub Actions

## Main Features

- Data cleaning and exploratory analysis
- Model comparison and hyperparameter tuning
- Experiment tracking and model versioning with MLflow
- Global and local explanations using SHAP
- REST API returning predictions and the three most influential SHAP factors
- Prediction logging
- Data drift monitoring using PSI
- Dockerized API deployment
- Automated tests and continuous integration

## Model Explainability – SHAP

SHAP is used to understand how the model produces its predictions.

### Global explanation

The global importance plot shows which features have the greatest influence on the model across the evaluated dataset.

![SHAP Global Feature Importance](reports/final_xgboost/figures/shap_global_bar.png)

### SHAP summary

The summary plot shows how feature values influence model predictions and the direction of their impact.

![SHAP Summary Plot](reports/final_xgboost/figures/shap_beeswarm.png)

### Local explanation

The waterfall plot explains the contribution of individual features to one specific prediction.

![SHAP Local Waterfall](reports/final_xgboost/figures/shap_local_waterfall.png)

## Drift Monitoring – PSI

The Population Stability Index (PSI) is used to compare reference and observed feature distributions.

The monitoring pipeline generates reports to identify potential changes in the input data.

### Drift visualization

![PSI Drift Monitoring](monitoring/reports/psi_top_features_drift.png)

A detected drift is a monitoring signal. It does not, by itself, prove that model accuracy has decreased. Further evaluation using labeled data is necessary.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome |
| GET | `/health` | Health check |
| GET | `/model-info` | Model information |
| GET | `/sample` | Example input |
| POST | `/predict` | Predict credit default risk and explain the result |

Interactive documentation: `http://localhost:8000/docs`

## Run with Docker

Build the image:

```bash
docker build -t credit-risk-xai-api:1.0 .
```

Run the API (requires a reachable MLflow tracking server and registered model):

```bash
docker run -d --name credit-risk-xai-api \
  -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  -e MODEL_VERSION=4 \
  -v ./monitoring:/app/monitoring \
  credit-risk-xai-api:1.0
```

Open `http://localhost:8000/docs`.

## Run Tests

```bash
python -m pytest -v
```

The API integration tests require the configured MLflow server and registered model.

## Continuous Integration – GitHub Actions

The GitHub Actions workflow automatically:

- Checks out the repository.
- Installs Python and test dependencies.
- Runs PSI unit tests.
- Checks Python syntax.
- Builds the Docker image.

The workflow runs on pushes and pull requests targeting the `main` or `master` branches.

## Project Structure

```text
credit-risk-xai-mlops/
├── app.py
├── Dockerfile
├── requirements.txt
├── requirements-docker.txt
├── data/
├── monitoring/
│   ├── calculate_psi.py
│   ├── psi_utils.py
│   └── reports/
├── reports/
│   └── final_xgboost/
│       └── figures/
├── tests/
└── .github/
    └── workflows/
        └── ci.yml
```

## Important Note

This project is an academic demonstration and is not intended for real-world credit approval decisions without further validation, probability calibration, fairness assessment and governance.