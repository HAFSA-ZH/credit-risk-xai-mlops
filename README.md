\# Credit Risk XAI – MLOps Pipeline



An end-to-end MLOps project for explainable credit default risk prediction using Machine Learning, SHAP, MLflow, FastAPI, Docker and data drift monitoring.



\## Project Overview



This project develops a machine learning pipeline to predict credit default risk using the UCI German Credit dataset.



The objective is not only to produce predictions, but also to explain model decisions and monitor changes in data and explanations over time.



\## Architecture



\- \*\*Data:\*\* UCI German Credit Dataset

\- \*\*Preprocessing:\*\* Pandas, Scikit-learn

\- \*\*Models:\*\* XGBoost and LightGBM

\- \*\*Hyperparameter optimization:\*\* Optuna

\- \*\*Experiment tracking and model registry:\*\* MLflow

\- \*\*Explainability:\*\* SHAP

\- \*\*API:\*\* FastAPI

\- \*\*Monitoring:\*\* Population Stability Index (PSI) applied to feature and explanation distributions

\- \*\*Containerization:\*\* Docker

\- \*\*Testing:\*\* Pytest

\- \*\*CI:\*\* GitHub Actions



\## Main Features



\- Data cleaning and exploratory analysis

\- Model comparison and hyperparameter tuning

\- Experiment tracking and model versioning with MLflow

\- Global and local explanations using SHAP

\- REST API returning predictions and the three most influential SHAP factors

\- Prediction logging

\- Data and explanation drift monitoring using PSI

\- Dockerized API deployment

\- Automated tests



\## API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | `/` | API welcome |

| GET | `/health` | Health check |

| GET | `/model-info` | Model information |

| GET | `/sample` | Example input |

| POST | `/predict` | Predict credit default risk and explain the result |



Interactive documentation: `/docs`



\## Run with Docker



Build the image:



```bash

docker build -t credit-risk-xai-api:1.0 .

```



Run the API (requires a reachable MLflow tracking server and registered model):



```bash

docker run -d --name credit-risk-xai-api \\

&#x20; -p 8000:8000 \\

&#x20; -e MLFLOW\_TRACKING\_URI=http://host.docker.internal:5000 \\

&#x20; -e MODEL\_VERSION=4 \\

&#x20; -v ./monitoring:/app/monitoring \\

&#x20; credit-risk-xai-api:1.0

```



Open `http://localhost:8000/docs`.



\## Run Tests



```bash

python -m pytest -v

```



The API integration tests require the configured MLflow server and registered model.



\## Monitoring



The project logs prediction inputs and SHAP values. PSI reports compare reference and production distributions to identify potential drift.



A detected drift is a monitoring signal; it does not by itself prove a decrease in model accuracy.



\## Project Structure



```text

credit-risk-xai-mlops/

├── app.py

├── Dockerfile

├── requirements.txt

├── requirements-docker.txt

├── data/

├── monitoring/

│   ├── calculate\_psi.py

│   ├── psi\_utils.py

│   └── reports/

├── reports/

├── tests/

└── .github/

&#x20;   └── workflows/

&#x20;       └── ci.yml

```



\## Important Note



This project is an academic demonstration and is not intended for real-world credit approval decisions without further validation, calibration, fairness assessment and governance.

