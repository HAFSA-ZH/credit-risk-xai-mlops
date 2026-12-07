
import mlflow
import mlflow.sklearn
import joblib
import json
import pandas as pd

from mlflow.tracking import MlflowClient


# 1. Configuration MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_registry_uri("http://127.0.0.1:5000")

client = MlflowClient()

print("Connexion a MLflow...")


# 2. Recuperer la version 2
model_version = client.get_model_version(
    name="CreditRiskXGBoost",
    version="2"
)

run_id = model_version.run_id

print("\nVersion :", model_version.version)
print("Run ID :", run_id)


# 3. Charger le modele depuis le Registry
print("\nChargement du modele depuis MLflow Registry...")

model = mlflow.sklearn.load_model(
    "models:/CreditRiskXGBoost/2"
)

print("Modele charge !")
print("Type :", type(model))


# 4. Telecharger l'explainer du meme Run
print("\nTelechargement de SHAP...")

explainer_path = mlflow.artifacts.download_artifacts(
    artifact_uri=(
        f"runs:/{run_id}/explainability/shap_explainer.joblib"
    )
)

explainer = joblib.load(explainer_path)

print("Explainer SHAP charge !")


# 5. Recuperer la configuration
config_path = mlflow.artifacts.download_artifacts(
    artifact_uri=(
        f"runs:/{run_id}/explainability/model_config.json"
    )
)

with open(config_path, "r") as file:
    config = json.load(file)

threshold = config["threshold"]

print("\nSeuil de decision :", threshold)


# 6. Tester une prediction
df = pd.read_csv("data/german_credit_clean.csv")

X = df.drop(columns=["default"])

sample = X.head(1)

prediction_score = model.predict_proba(sample)[0, 1]

prediction = int(prediction_score >= threshold)

print("\n===== TEST DE PREDICTION =====")

print("Score du modele :", round(float(prediction_score), 4))
print("Seuil :", threshold)
print("Prediction :", prediction)

print("\n================================")
print("VERIFICATION MLFLOW REUSSIE !")
print("================================")
