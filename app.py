
from datetime import datetime, timezone
from threading import Lock
from contextlib import asynccontextmanager
from pathlib import Path
import os
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from mlflow.tracking import MlflowClient


# ==================================================
# 1. CONFIGURATION
# ==================================================

MLFLOW_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODEL_NAME = "CreditRiskXGBoost"
MODEL_VERSION = os.getenv("MODEL_VERSION", "2")
FEATURE_COLUMNS = [
    "checking_account",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings",
    "employment",
    "installment_rate",
    "personal_status",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_plans",
    "housing",
    "existing_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker"
]

NUMERICAL_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "people_liable"
]

CATEGORICAL_FEATURES = [
    col for col in FEATURE_COLUMNS
    if col not in NUMERICAL_FEATURES
]


# ==================================================
# 2. STOCKAGE DES COMPOSANTS
# ==================================================

STATE = {}

# Dossier de monitoring
LOG_DIR = Path("monitoring")
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Fichier contenant les nouvelles predictions
PREDICTION_LOG = LOG_DIR / "prediction_logs.csv"

# Protection des ecritures simultanees
LOG_LOCK = Lock()


# ==================================================
# 3. CHARGEMENT DU MODELE DEPUIS MLFLOW
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\n========================================")
    print("DEMARRAGE CREDIT RISK XAI API")
    print("========================================")

    # Configuration MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_registry_uri(MLFLOW_URI)

    client = MlflowClient()

    # ----------------------------------------------
    # A. Recuperer la version du modele
    # ----------------------------------------------

    version_info = client.get_model_version(
        name=MODEL_NAME,
        version=MODEL_VERSION
    )

    run_id = version_info.run_id

    print("\nModel :", MODEL_NAME)
    print("Version :", MODEL_VERSION)
    print("Run ID :", run_id)

    # ----------------------------------------------
    # B. Charger le pipeline XGBoost
    # ----------------------------------------------

    print("\nChargement du modele MLflow...")

    pipeline = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{MODEL_VERSION}"
    )

    print("Modele XGBoost charge !")

    # ----------------------------------------------
    # C. Charger l'explainer SHAP
    # ----------------------------------------------

    print("\nChargement de SHAP...")

    explainer_path = mlflow.artifacts.download_artifacts(
        artifact_uri=(
            f"runs:/{run_id}/explainability/shap_explainer.joblib"
        )
    )

    explainer = joblib.load(explainer_path)

    print("Explainer SHAP charge !")

    # ----------------------------------------------
    # D. Charger le seuil de decision
    # ----------------------------------------------

    config_path = mlflow.artifacts.download_artifacts(
        artifact_uri=(
            f"runs:/{run_id}/explainability/model_config.json"
        )
    )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    threshold = float(config["threshold"])

    print("Seuil de decision :", threshold)

    # ----------------------------------------------
    # E. Recuperer le preprocesseur
    # ----------------------------------------------

    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    encoder = preprocessor.named_transformers_["categorical"]

    allowed_categories = {
        col: set(str(value) for value in categories)
        for col, categories in zip(
            CATEGORICAL_FEATURES,
            encoder.categories_
        )
    }

    # ----------------------------------------------
    # F. Charger le dataset de reference
    # ----------------------------------------------

    df_reference = pd.read_csv(
        "data/german_credit_clean.csv"
    )

    # ----------------------------------------------
    # G. Initialiser les composants
    # ----------------------------------------------

    STATE.update({

        "pipeline": pipeline,

        "explainer": explainer,

        "preprocessor": preprocessor,

        "feature_names": feature_names,

        "allowed_categories": allowed_categories,

        "threshold": threshold,

        "model_version": MODEL_VERSION,

        "run_id": run_id,

        "df_reference": df_reference

    })

    print("\nNombre de features SHAP :", len(feature_names))

    print("\nAPI initialisee avec succes !")

    yield

    # Arret de l'application
    STATE.clear()

    print("\nAPI arretee.")


# ==================================================
# 4. CREATION DE FASTAPI
# ==================================================

app = FastAPI(

    title="Credit Risk XAI API",

    description=(
        "Prediction du risque de defaut avec "
        "XGBoost, SHAP et MLflow."
    ),

    version="2.0.0",

    lifespan=lifespan

)


# ==================================================
# 5. SCHEMA DES DONNEES
# ==================================================

class CreditApplication(BaseModel):

    checking_account: str

    duration_months: int = Field(ge=4, le=72)

    credit_history: str

    purpose: str

    credit_amount: int = Field(ge=250, le=18424)

    savings: str

    employment: str

    installment_rate: int = Field(ge=1, le=4)

    personal_status: str

    other_debtors: str

    residence_since: int = Field(ge=1, le=4)

    property: str

    age: int = Field(ge=19, le=75)

    other_plans: str

    housing: str

    existing_credits: int = Field(ge=1, le=4)

    job: str

    people_liable: int = Field(ge=1, le=2)

    telephone: str

    foreign_worker: str


# ==================================================
# 6. PAGE D'ACCUEIL
# ==================================================

@app.get("/")
def home():

    return {

        "message": "Welcome to Credit Risk XAI API",

        "model": "XGBoost",

        "model_registry": MODEL_NAME,

        "model_version": MODEL_VERSION,

        "explainability": "SHAP TreeExplainer",

        "monitoring": "PSI",

        "endpoints": [
            "/health",
            "/model-info",
            "/sample",
            "/predict",
            "/docs"
        ]

    }


# ==================================================
# 7. VERIFICATION DE L'API
# ==================================================

@app.get("/health")
def health():

    return {

        "status": "healthy",

        "model_loaded": "pipeline" in STATE,

        "explainer_loaded": "explainer" in STATE

    }


# ==================================================
# 8. INFORMATIONS DU MODELE
# ==================================================

@app.get("/model-info")
def model_info():

    if not STATE:

        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    return {

        "model": MODEL_NAME,

        "version": STATE["model_version"],

        "run_id": STATE["run_id"],

        "threshold": STATE["threshold"],

        "explainer": "SHAP TreeExplainer"

    }


# ==================================================
# 9. FOURNIR UN EXEMPLE DE CLIENT
# ==================================================

@app.get("/sample")
def sample():

    if not STATE:

        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    example = STATE["df_reference"].drop(
        columns=["default"]
    ).iloc[0]

    result = {}

    for col, value in example.items():

        if isinstance(value, (np.integer, int)):

            result[col] = int(value)

        else:

            result[col] = str(value)

    return result


# ==================================================
# 10. PREDICTION ET EXPLICATION SHAP
# ==================================================

@app.post("/predict")
def predict(application: CreditApplication):

    if not STATE:

        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    try:

        # ------------------------------------------
        # A. Recuperer les informations du client
        # ------------------------------------------

        if hasattr(application, "model_dump"):

            data = application.model_dump()

        else:

            data = application.dict()

        input_data = pd.DataFrame(
            [data],
            columns=FEATURE_COLUMNS
        )

        # ------------------------------------------
        # B. Verifier les categories
        # ------------------------------------------

        for col in CATEGORICAL_FEATURES:

            value = str(input_data.iloc[0][col])

            if value not in STATE["allowed_categories"][col]:

                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": "Unknown category",
                        "column": col,
                        "received_value": value
                    }
                )

        # ------------------------------------------
        # C. Recuperer le modele
        # ------------------------------------------

        pipeline = STATE["pipeline"]

        threshold = STATE["threshold"]

        # ------------------------------------------
        # D. Calculer le score de defaut
        # ------------------------------------------

        probability = float(
            pipeline.predict_proba(input_data)[0, 1]
        )

        # ------------------------------------------
        # E. Appliquer le seuil Optuna
        # ------------------------------------------

        prediction = int(
            probability >= threshold
        )

        risk = (
            "High risk"
            if prediction == 1
            else "Low risk"
        )

        # ------------------------------------------
        # F. Transformer les donnees
        # ------------------------------------------

        preprocessor = STATE["preprocessor"]

        transformed = preprocessor.transform(input_data)

        if hasattr(transformed, "toarray"):

            transformed = transformed.toarray()

        transformed_df = pd.DataFrame(
            transformed,
            columns=STATE["feature_names"]
        )

        # ------------------------------------------
        # G. Calculer les valeurs SHAP
        # ------------------------------------------

        explainer = STATE["explainer"]

        explanation = explainer(transformed_df)

        shap_values = np.asarray(
            explanation.values
        )

        # Extraire les contributions de la classe defaut
        if shap_values.ndim == 3:

            class_index = (
                1 if shap_values.shape[-1] > 1 else 0
            )

            local_values = shap_values[
                0, :, class_index
            ]

        else:

            local_values = shap_values[0, :]

        # Verifier la coherence des dimensions
        if len(local_values) != len(STATE["feature_names"]):

            raise RuntimeError(
                "Mismatch between SHAP values and feature names"
            )

        # ------------------------------------------
        # H. Identifier les trois facteurs principaux
        # ------------------------------------------

        top_indices = np.argsort(
            np.abs(local_values)
        )[::-1][:3]

        top_factors = []

        feature_names = STATE["feature_names"]

        for index in top_indices:

            value = float(local_values[index])

            if value > 0:

                impact = "increases_default_score"

            elif value < 0:

                impact = "decreases_default_score"

            else:

                impact = "neutral"

            feature = str(feature_names[index])

            feature = feature.replace(
                "numerical__", ""
            ).replace(
                "categorical__", ""
            )

            top_factors.append({

                "feature": feature,

                "shap_value": round(value, 6),

                "encoded_value": float(
                    transformed_df.iloc[0, index]
                ),

                "impact": impact

            })

        # ------------------------------------------
        # I. ENREGISTRER LES DONNEES POUR LE MONITORING
        # ------------------------------------------

        log_record = {

            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "model": MODEL_NAME,

            "model_version": MODEL_VERSION,

            "prediction": prediction,

            "estimated_default_probability": probability,

            "decision_threshold": threshold

        }

        # Enregistrer les 20 variables originales
        for col in FEATURE_COLUMNS:

            log_record[f"input__{col}"] = data[col]

        # Enregistrer les 61 valeurs SHAP
        for feature_name, shap_value in zip(
            STATE["feature_names"],
            local_values
        ):

            log_record[f"shap__{feature_name}"] = float(
                shap_value
            )

        # Ajouter une ligne au CSV
        with LOG_LOCK:

            pd.DataFrame([log_record]).to_csv(

                PREDICTION_LOG,

                mode="a",

                header=not PREDICTION_LOG.exists(),

                index=False,

                encoding="utf-8"

            )

        print(
            "Prediction et 61 valeurs SHAP enregistrees."
        )

        # ------------------------------------------
        # J. RETOURNER LES RESULTATS
        # ------------------------------------------

        return {

            "prediction": prediction,

            "risk": risk,

            "estimated_default_probability": round(
                probability, 4
            ),

            "decision_threshold": threshold,

            "model": MODEL_NAME,

            "model_version": MODEL_VERSION,

            "top_3_factors": top_factors,

            "explanation_scale": "raw_margin_log_odds",

            "probability_calibration": "not_assessed"

        }

    except HTTPException:

        raise

    except Exception as error:

        print("Prediction error:", str(error))

        raise HTTPException(

            status_code=500,

            detail=f"Prediction error: {str(error)}"

        )
