
import json
import joblib
import optuna
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from pathlib import Path

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from mlflow.models import infer_signature


# ==========================================
# 1. CONFIGURATION
# ==========================================

N_TRIALS = 20
RANDOM_STATE = 42

OPTUNA_STORAGE = "sqlite:///optuna_studies.db"

MLFLOW_URI = "http://127.0.0.1:5000"

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_registry_uri(MLFLOW_URI)

mlflow.set_experiment("Credit_Risk_XAI")

optuna.logging.set_verbosity(optuna.logging.INFO)

print("=" * 60)
print("OPTUNA : XGBOOST VS LIGHTGBM")
print("=" * 60)


# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

df = pd.read_csv("data/german_credit_clean.csv")

X = df.drop(columns=["default"])
y = df["default"]

numerical_features = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "people_liable"
]

categorical_features = [
    col for col in X.columns
    if col not in numerical_features
]


# ==========================================
# 3. SEPARATION DES DONNEES
# ==========================================

# Jeu de test conserve pour l'evaluation finale.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Une partie pour Optuna et une partie pour
# selectionner le seuil sans utiliser le test.

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=21,
    stratify=y_train
)

print("\nTaille optimisation :", X_fit.shape)
print("Taille validation seuil :", X_val.shape)
print("Taille test final :", X_test.shape)


# ==========================================
# 4. PRETRAITEMENT
# ==========================================

def create_pipeline(model):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )


# ==========================================
# 5. CONSTRUCTION DES MODELES
# ==========================================

def create_model(model_name, trial):

    if model_name == "XGBoost":

        params = {

            "n_estimators": trial.suggest_int(
                "n_estimators", 150, 500, step=50
            ),

            "max_depth": trial.suggest_int(
                "max_depth", 2, 6
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.15, log=True
            ),

            "subsample": trial.suggest_float(
                "subsample", 0.7, 1.0
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),

            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1, 10, log=True
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-5, 2.0, log=True
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda", 0.1, 10.0, log=True
            ),

            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, 3.0
            )
        }

        model = XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1
        )

    else:

        max_depth = trial.suggest_int(
            "max_depth", 3, 8
        )

        params = {

            "n_estimators": trial.suggest_int(
                "n_estimators", 150, 500, step=50
            ),

            "max_depth": max_depth,

            "num_leaves": trial.suggest_int(
                "num_leaves",
                7,
                min(31, 2 ** max_depth)
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.15, log=True
            ),

            "subsample": trial.suggest_float(
                "subsample", 0.7, 1.0
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),

            "min_child_samples": trial.suggest_int(
                "min_child_samples", 5, 30
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-5, 2.0, log=True
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda", 0.1, 10.0, log=True
            ),

            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, 3.0
            )
        }

        model = LGBMClassifier(
            **params,
            objective="binary",
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=-1,
            subsample_freq=1
        )

    return model


# ==========================================
# 6. FONCTION OBJECTIF OPTUNA
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


def create_objective(model_name):

    def objective(trial):

        model = create_model(
            model_name,
            trial
        )

        pipeline = create_pipeline(model)

        scores = cross_val_score(
            pipeline,
            X_fit,
            y_fit,
            cv=cv,
            scoring="average_precision",
            n_jobs=1
        )

        mean_score = float(scores.mean())

        trial.set_user_attr(
            "cv_std",
            float(scores.std())
        )

        return mean_score

    return objective


# ==========================================
# 7. CALCUL DES METRIQUES
# ==========================================

def evaluate_threshold(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f2": float(
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0
            )
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ==========================================
# 8. CREER LES DOSSIERS
# ==========================================

Path("models/optuna").mkdir(
    parents=True,
    exist_ok=True
)

Path("reports/optuna").mkdir(
    parents=True,
    exist_ok=True
)

Path("artifacts/optuna").mkdir(
    parents=True,
    exist_ok=True
)

final_results = []


# ==========================================
# 9. OPTIMISATION DES DEUX MODELES
# ==========================================

for model_name in ["XGBoost", "LightGBM"]:

    print("\n" + "=" * 60)
    print("OPTIMISATION :", model_name)
    print("=" * 60)

    study_name = (
        f"{model_name}_GermanCredit_AP_v1"
    )

    sampler = optuna.samplers.TPESampler(
        seed=RANDOM_STATE,
        n_startup_trials=5
    )

    study = optuna.create_study(
        study_name=study_name,
        storage=OPTUNA_STORAGE,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True
    )

    # Si le script est relance, ne pas refaire
    # les essais deja termines.
    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )

    remaining_trials = max(
        0,
        N_TRIALS - completed_trials
    )

    if remaining_trials > 0:

        print(
            f"\nEssais restants : {remaining_trials}"
        )

        study.optimize(
            create_objective(model_name),
            n_trials=remaining_trials
        )

    else:

        print("\nLes 20 essais sont deja termines.")

    # --------------------------------------
    # A. MEILLEURS PARAMETRES
    # --------------------------------------

    print("\nMeilleur score CV :")
    print(round(study.best_value, 4))

    print("\nMeilleurs parametres :")

    for key, value in study.best_params.items():
        print(f"{key} : {value}")

    # --------------------------------------
    # B. CREER LE MEILLEUR MODELE
    # --------------------------------------

    class FixedTrial:

        def __init__(self, params):
            self.params = params

        def suggest_int(self, name, low, high, step=1):
            return self.params[name]

        def suggest_float(
            self, name, low, high,
            step=None, log=False
        ):
            return self.params[name]

    best_model = create_model(
        model_name,
        FixedTrial(study.best_params)
    )

    best_pipeline = create_pipeline(best_model)

    # --------------------------------------
    # C. SELECTION DU SEUIL SUR VALIDATION
    # --------------------------------------

    print("\nSelection du seuil avec F2...")

    threshold_pipeline = create_pipeline(
        create_model(
            model_name,
            FixedTrial(study.best_params)
        )
    )

    threshold_pipeline.fit(
        X_fit,
        y_fit
    )

    validation_probabilities = (
        threshold_pipeline.predict_proba(X_val)[:, 1]
    )

    threshold_results = []

    for threshold in np.arange(0.10, 0.91, 0.01):

        metrics = evaluate_threshold(
            y_val,
            validation_probabilities,
            float(threshold)
        )

        threshold_results.append({
            "threshold": float(threshold),
            **metrics
        })

    best_threshold_result = max(
        threshold_results,
        key=lambda x: (
            x["f2"],
            x["precision"]
        )
    )

    best_threshold = best_threshold_result[
        "threshold"
    ]

    print("Seuil retenu :", round(best_threshold, 2))
    print("Recall validation :", round(
        best_threshold_result["recall"], 4
    ))
    print("Precision validation :", round(
        best_threshold_result["precision"], 4
    ))
    print("F2 validation :", round(
        best_threshold_result["f2"], 4
    ))

    # --------------------------------------
    # D. REENTRAINEMENT SUR LES 800 CLIENTS
    # --------------------------------------

    print("\nEntrainement sur les 800 clients...")

    best_pipeline.fit(
        X_train,
        y_train
    )

    # --------------------------------------
    # E. EVALUATION FINALE
    # --------------------------------------

    test_probabilities = (
        best_pipeline.predict_proba(X_test)[:, 1]
    )

    test_metrics_05 = evaluate_threshold(
        y_test,
        test_probabilities,
        0.50
    )

    test_metrics_tuned = evaluate_threshold(
        y_test,
        test_probabilities,
        best_threshold
    )

    test_metrics_tuned["roc_auc"] = float(
        roc_auc_score(y_test, test_probabilities)
    )

    test_metrics_tuned["pr_auc"] = float(
        average_precision_score(
            y_test,
            test_probabilities
        )
    )

    print("\nTEST - SEUIL 0.50")
    print(test_metrics_05)

    print("\nTEST - SEUIL OPTIMISE")
    print(test_metrics_tuned)

    # --------------------------------------
    # F. SAUVEGARDE DU MODELE
    # --------------------------------------

    model_path = (
        Path("models/optuna")
        / f"{model_name.lower()}_optuna.joblib"
    )

    joblib.dump(
        best_pipeline,
        model_path
    )

    # --------------------------------------
    # G. SAUVEGARDE DES RESULTATS
    # --------------------------------------

    model_result = {

        "model": model_name,

        "best_cv_average_precision": float(
            study.best_value
        ),

        "best_parameters": study.best_params,

        "selected_threshold": float(
            best_threshold
        ),

        "validation_metrics": best_threshold_result,

        "test_metrics_threshold_05": test_metrics_05,

        "test_metrics_optimized": test_metrics_tuned
    }

    result_path = (
        Path("artifacts/optuna")
        / f"{model_name.lower()}_results.json"
    )

    with open(result_path, "w") as file:
        json.dump(
            model_result,
            file,
            indent=4
        )

    trials_path = (
        Path("reports/optuna")
        / f"{model_name.lower()}_trials.csv"
    )

    study.trials_dataframe().to_csv(
        trials_path,
        index=False
    )

    # --------------------------------------
    # H. ENREGISTREMENT MLFLOW
    # --------------------------------------

    with mlflow.start_run(
        run_name=f"{model_name}_Optuna_Tuned"
    ) as run:

        mlflow.log_params({
            "model_type": model_name,
            "optimization": "Optuna_TPE",
            "n_trials": N_TRIALS,
            "cv_folds": 5,
            "objective": "average_precision",
            "threshold_method": "F2",
            "selected_threshold": best_threshold,
            "random_state": RANDOM_STATE
        })

        mlflow.log_params({
            f"best_{key}": str(value)
            for key, value in study.best_params.items()
        })

        mlflow.log_metrics({
            "best_cv_average_precision": float(
                study.best_value
            ),

            "validation_f2": best_threshold_result["f2"],
            "validation_recall": best_threshold_result["recall"],
            "validation_precision": best_threshold_result["precision"]
        })

        mlflow.log_metrics({
            f"test_05_{key}": float(value)
            for key, value in test_metrics_05.items()
        })

        mlflow.log_metrics({
            f"test_optimized_{key}": float(value)
            for key, value in test_metrics_tuned.items()
        })

        mlflow.log_artifact(
            str(result_path),
            artifact_path="optuna"
        )

        mlflow.log_artifact(
            str(trials_path),
            artifact_path="optuna"
        )

        example = X_train.head(3)

        signature = infer_signature(
            example,
            best_pipeline.predict(example)
        )

        mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            name=f"{model_name.lower()}-optuna-pipeline",
            signature=signature,
            input_example=example,
            serialization_format="cloudpickle"
        )

        print("\nRun MLflow :", run.info.run_id)

    # --------------------------------------
    # I. RESULTAT GLOBAL
    # --------------------------------------

    final_results.append({

        "model": model_name,

        "cv_average_precision": study.best_value,

        "threshold": best_threshold,

        "test_accuracy": test_metrics_tuned["accuracy"],

        "test_precision": test_metrics_tuned["precision"],

        "test_recall": test_metrics_tuned["recall"],

        "test_f1": test_metrics_tuned["f1"],

        "test_f2": test_metrics_tuned["f2"],

        "test_roc_auc": test_metrics_tuned["roc_auc"],

        "test_pr_auc": test_metrics_tuned["pr_auc"]
    })

    print("\nModele sauvegarde :", model_path)


# ==========================================
# 10. TABLEAU FINAL
# ==========================================

comparison = pd.DataFrame(final_results)

comparison = comparison.set_index("model")

comparison.to_csv(
    "reports/optuna_comparison.csv"
)

print("\n" + "=" * 65)
print("RESULTATS OPTUNA : XGBOOST VS LIGHTGBM")
print("=" * 65)

print(comparison.round(4).to_string())

print("\nTableau : reports/optuna_comparison.csv")

print("\nOPTIMISATION TERMINEE !")
