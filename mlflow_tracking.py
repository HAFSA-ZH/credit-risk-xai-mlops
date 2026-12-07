
import json
import joblib
import mlflow
import mlflow.sklearn
import shap
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from mlflow.models import infer_signature


# ==========================================
# 1. CONFIGURATION MLFLOW
# ==========================================

print("Configuration de MLflow...")

TRACKING_URI = "sqlite:///mlflow.db"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

mlflow.set_experiment("Credit_Risk_XAI")

print("MLflow configure !")


# ==========================================
# 2. CHARGER LE MODELE ET LES METRIQUES
# ==========================================

print("\nChargement du modele...")

pipeline = joblib.load(
    "models/credit_risk_pipeline.joblib"
)

with open("artifacts/metrics.json", "r") as f:
    metrics = json.load(f)

print("Modele charge !")


# ==========================================
# 3. PREPARER UN EXEMPLE D'ENTREE
# ==========================================

df = pd.read_csv("data/german_credit_clean.csv")

X = df.drop(columns=["default"])
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

input_example = X_train.head(5)

predictions_example = pipeline.predict(input_example)

signature = infer_signature(
    input_example,
    predictions_example
)


# ==========================================
# 4. SAUVEGARDER L'EXPLAINER SHAP
# ==========================================

print("\nSauvegarde de l'explainer SHAP...")

model = pipeline.named_steps["model"]

explainer = shap.TreeExplainer(model)

Path("artifacts").mkdir(exist_ok=True)

joblib.dump(
    explainer,
    "artifacts/shap_explainer.joblib"
)

print("Explainer SHAP sauvegarde !")


# ==========================================
# 5. CREER UNE EXPERIENCE MLFLOW
# ==========================================

print("\nEnregistrement dans MLflow...")

with mlflow.start_run(
    run_name="XGBoost_SHAP_Baseline"
) as run:

    # Parametres du projet
    mlflow.log_params({
        "model_type": "XGBoost",
        "dataset": "German Credit UCI",
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "test_ratio": 0.20,
        "random_state": 42,
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "explainer": "SHAP TreeExplainer",
        "shap_features": 61
    })

    # Metriques
    mlflow.log_metrics(metrics)

    # Informations supplementaires
    mlflow.set_tags({
        "project": "Credit Risk XAI MLOps",
        "model": "XGBoost",
        "explainability": "SHAP",
        "dataset": "German Credit"
    })

    # Enregistrer les fichiers SHAP
    mlflow.log_artifacts(
        "artifacts",
        artifact_path="explainability"
    )

    # Enregistrer les graphiques
    mlflow.log_artifacts(
        "reports/figures",
        artifact_path="explainability/figures"
    )

    # Enregistrer et versionner le modele
    
    model_info = mlflow.sklearn.log_model(
    sk_model=pipeline,
    name="credit-risk-pipeline",
    registered_model_name="CreditRiskXGBoost",
    signature=signature,
    input_example=input_example,
    skops_trusted_types=[
        "xgboost.core.Booster",
        "xgboost.sklearn.XGBClassifier"
    ]
)


    print("\nExperience enregistree !")

    print("Run ID :", run.info.run_id)
    print("Model ID :", model_info.model_id)


# ==========================================
# 6. RESULTAT FINAL
# ==========================================

print("\n================================")
print("INTEGRATION MLFLOW TERMINEE !")
print("================================")

print("Experience : Credit_Risk_XAI")
print("Modele : CreditRiskXGBoost")
print("Metriques :", metrics)

print("\nBase de donnees : mlflow.db")
