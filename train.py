
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# ========================================
# 1. CHARGEMENT DES DONNEES
# ========================================

print("Chargement des donnees...")

df = pd.read_csv("data/german_credit_clean.csv")

X = df.drop(columns=["default"])
y = df["default"]

print("Dimensions :", X.shape)


# ========================================
# 2. IDENTIFICATION DES VARIABLES
# ========================================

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

print("\nVariables numeriques :", len(numerical_features))
print("Variables categorielles :", len(categorical_features))


# ========================================
# 3. SEPARATION TRAIN / TEST
# ========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTaille train :", X_train.shape)
print("Taille test :", X_test.shape)


# ========================================
# 4. PRETRAITEMENT
# ========================================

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


# ========================================
# 5. CREATION DU MODELE XGBOOST
# ========================================

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=4
)


# ========================================
# 6. CONSTRUCTION DU PIPELINE
# ========================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", xgb_model)
    ]
)


# ========================================
# 7. ENTRAINEMENT
# ========================================

print("\nEntrainement du modele XGBoost...")

pipeline.fit(X_train, y_train)

print("Entrainement termine !")


# ========================================
# 8. PREDICTIONS
# ========================================

y_pred = pipeline.predict(X_test)

y_proba = pipeline.predict_proba(X_test)[:, 1]


# ========================================
# 9. EVALUATION
# ========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_proba)


print("\n========== RESULTATS ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")


# ========================================
# 10. MATRICE DE CONFUSION
# ========================================

cm = confusion_matrix(y_test, y_pred)

print("\nMatrice de confusion :")
print(cm)

print("\nRapport de classification :")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Sans defaut",
            "Avec defaut"
        ],
        zero_division=0
    )
)


# ========================================
# 11. SAUVEGARDE DU MODELE
# ========================================

Path("models").mkdir(exist_ok=True)
Path("artifacts").mkdir(exist_ok=True)

joblib.dump(
    pipeline,
    "models/credit_risk_pipeline.joblib"
)


# Sauvegarder les metriques
metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc)
}

with open("artifacts/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)


print("\nModele sauvegarde avec succes !")
print("Fichier : models/credit_risk_pipeline.joblib")
print("Metriques : artifacts/metrics.json")
