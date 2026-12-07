
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from mlflow.models import infer_signature


# ==========================================
# 1. CONFIGURATION
# ==========================================

print("Configuration MLflow...")

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_registry_uri("http://127.0.0.1:5000")

mlflow.set_experiment("Credit_Risk_XAI_Docker")

# ==========================================
# 2. CHARGEMENT DU MODELE
# ==========================================

print("\nChargement du modele optimise...")

pipeline = joblib.load(
    "models/optuna/xgboost_optuna.joblib"
)

explainer = joblib.load(
    "artifacts/final_xgboost/shap_explainer.joblib"
)

print("Modele et explainer charges !")


# ==========================================
# 3. CHARGEMENT DES RESULTATS
# ==========================================

with open(
    "artifacts/optuna/xgboost_results.json",
    "r"
) as f:

    tuning_results = json.load(f)

with open(
    "artifacts/final_xgboost/model_config.json",
    "r"
) as f:

    model_config = json.load(f)

best_params = tuning_results["best_parameters"]

threshold = model_config["threshold"]


# ==========================================
# 4. PREPARER LA SIGNATURE
# ==========================================

df = pd.read_csv(
    "data/german_credit_clean.csv"
)

X = df.drop(columns=["default"])

input_example = X.head(5)

predictions = pipeline.predict(
    input_example
)

signature = infer_signature(
    input_example,
    predictions
)


# ==========================================
# 5. ENREGISTREMENT MLFLOW
# ==========================================

print("\nEnregistrement du modele et SHAP...")

with mlflow.start_run(
    run_name="XGBoost_Optuna_Final_SHAP"
) as run:

    # Parametres
    mlflow.log_params({
        "model_type": "XGBoost",
        "optimization": "Optuna_TPE",
        "explainer": "SHAP TreeExplainer",
        "decision_threshold": threshold,
        "threshold_objective": "F2",
        "best_cv_metric": "Average Precision",
        "registered_model": "CreditRiskXGBoost"
    })

    # Hyperparametres optimises
    mlflow.log_params({
        f"best_{key}": str(value)
        for key, value in best_params.items()
    })

    # Metriques de validation
    validation = tuning_results["validation_metrics"]

    mlflow.log_metrics({
        "cv_average_precision": float(
            tuning_results["best_cv_average_precision"]
        ),
        "validation_precision": float(
            validation["precision"]
        ),
        "validation_recall": float(
            validation["recall"]
        ),
        "validation_f2": float(
            validation["f2"]
        )
    })

    # Les resultats de test precedents ne sont
    # pas consideres comme une evaluation independante.
    mlflow.set_tags({
        "project": "Credit Risk XAI MLOps",
        "dataset": "German Credit UCI",
        "explainability": "SHAP",
        "model_selection": "Optuna",
        "evaluation_note": "Test set previously inspected",
        "model_role": "Optimized candidate"
    })

    # Enregistrer les fichiers SHAP
    print("\nEnregistrement des explications SHAP...")

    mlflow.log_artifacts(
        "artifacts/final_xgboost",
        artifact_path="explainability"
    )

    # Enregistrer les graphiques
    mlflow.log_artifacts(
        "reports/final_xgboost/figures",
        artifact_path="explainability/figures"
    )

    # Enregistrer le rapport Optuna
    mlflow.log_artifact(
        "artifacts/optuna/xgboost_results.json",
        artifact_path="optimization"
    )

    # Enregistrer et versionner le modele
    print("\nCreation de la version dans Model Registry...")

    model_info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="credit-risk-xgboost-final",
        registered_model_name="CreditRiskXGBoost",
        signature=signature,
        input_example=input_example,
        serialization_format="cloudpickle"
    )

    print("\nENREGISTREMENT TERMINE !")

    print("Run ID :", run.info.run_id)
    print("Model ID :", model_info.model_id)


# ==========================================
# 6. RESULTAT
# ==========================================

print("\n======================================")
print("MODELE FINAL ENREGISTRE DANS MLFLOW")
print("======================================")

print("Model Registry : CreditRiskXGBoost")
print("Seuil :", threshold)
print("Explainer : SHAP TreeExplainer")
