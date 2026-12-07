
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from mlflow.models import infer_signature


# ==========================================
# 1. CONFIGURATION
# ==========================================

print("=" * 55)
print("COMPARAISON XGBOOST VS LIGHTGBM")
print("=" * 55)

# Le serveur MLflow doit etre demarre sur le port 5000
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_registry_uri("http://127.0.0.1:5000")

mlflow.set_experiment("Credit_Risk_XAI")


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
# 3. SEPARATION TRAIN / TEST
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain :", X_train.shape)
print("Test  :", X_test.shape)


# ==========================================
# 4. VALIDATION CROISEE
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision"
}


# ==========================================
# 5. DEFINITION DES DEUX MODELES
# ==========================================

models = {

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=4
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        objective="binary",
        random_state=42,
        n_jobs=4,
        verbosity=-1
    )
}


# ==========================================
# 6. ENTRAINER ET COMPARER
# ==========================================

results = []

Path("models/comparison").mkdir(
    parents=True,
    exist_ok=True
)

Path("reports").mkdir(exist_ok=True)


for model_name, estimator in models.items():

    print("\n" + "=" * 55)
    print("MODELE :", model_name)
    print("=" * 55)

    # Nouveau preprocesseur pour chaque modele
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

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ]
    )

    with mlflow.start_run(
        run_name=f"{model_name}_Comparison"
    ) as run:

        # -----------------------------
        # A. Validation croisee
        # -----------------------------

        print("\nValidation croisee (5 folds)...")

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False
        )

        for metric_name in scoring:

            scores = cv_results[
                f"test_{metric_name}"
            ]

            mean_score = scores.mean()
            std_score = scores.std()

            mlflow.log_metric(
                f"cv_{metric_name}_mean",
                float(mean_score)
            )

            mlflow.log_metric(
                f"cv_{metric_name}_std",
                float(std_score)
            )

            print(
                f"CV {metric_name}: "
                f"{mean_score:.4f} "
                f"+/- {std_score:.4f}"
            )

        # -----------------------------
        # B. Entrainement final
        # -----------------------------

        print("\nEntrainement sur les 800 clients...")

        pipeline.fit(X_train, y_train)

        # -----------------------------
        # C. Predictions sur le test
        # -----------------------------

        y_pred = pipeline.predict(X_test)

        y_proba = pipeline.predict_proba(X_test)[:, 1]

        # -----------------------------
        # D. Calcul des metriques
        # -----------------------------

        metrics = {
            "test_accuracy": accuracy_score(
                y_test, y_pred
            ),

            "test_precision": precision_score(
                y_test, y_pred, zero_division=0
            ),

            "test_recall": recall_score(
                y_test, y_pred, zero_division=0
            ),

            "test_f1": f1_score(
                y_test, y_pred, zero_division=0
            ),

            "test_roc_auc": roc_auc_score(
                y_test, y_proba
            ),

            "test_pr_auc": average_precision_score(
                y_test, y_proba
            )
        }

        mlflow.log_metrics({
            key: float(value)
            for key, value in metrics.items()
        })

        # Matrice de confusion
        tn, fp, fn, tp = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        ).ravel()

        mlflow.log_metrics({
            "test_tn": int(tn),
            "test_fp": int(fp),
            "test_fn": int(fn),
            "test_tp": int(tp)
        })

        # -----------------------------
        # E. Enregistrer les parametres
        # -----------------------------

        params = estimator.get_params()

        mlflow.log_params({
            "model_type": model_name,
            "dataset": "German Credit UCI",
            "dataset_size": len(df),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "cv_folds": 5,
            "random_state": 42,
            "decision_threshold": 0.5,
            "preprocessing": "OneHotEncoder"
        })

        mlflow.set_tags({
            "project": "Credit Risk XAI MLOps",
            "comparison": "XGBoost_vs_LightGBM"
        })

        for key, value in params.items():

            if value is not None:
                mlflow.log_param(
                    f"model_{key}",
                    str(value)
                )

        # -----------------------------
        # F. Enregistrer le pipeline
        # -----------------------------

        example = X_train.head(3)

        signature = infer_signature(
            example,
            pipeline.predict(example)
        )

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name=f"{model_name.lower()}-pipeline",
            signature=signature,
            input_example=example,
            serialization_format="cloudpickle"
        )

        # Sauvegarder localement
        joblib.dump(
            pipeline,
            f"models/comparison/{model_name.lower()}_pipeline.joblib"
        )

        # -----------------------------
        # G. Affichage
        # -----------------------------

        print("\nRESULTATS SUR LE TEST :")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nMatrice de confusion :")
        print([[tn, fp], [fn, tp]])

        results.append({
            "model": model_name,
            **metrics
        })

        print("\nRun MLflow :", run.info.run_id)


# ==========================================
# 7. TABLEAU FINAL DE COMPARAISON
# ==========================================

comparison = pd.DataFrame(results)

comparison = comparison.set_index("model")

comparison.to_csv(
    "reports/model_comparison.csv"
)

print("\n" + "=" * 65)
print("COMPARAISON FINALE XGBOOST VS LIGHTGBM")
print("=" * 65)

print(comparison.round(4).to_string())

print("\nFichier enregistre :")
print("reports/model_comparison.csv")

print("\nModeles sauvegardes dans :")
print("models/comparison/")

print("\nCOMPARAISON TERMINEE !")
