
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path
from sklearn.model_selection import train_test_split


# ======================================
# 1. CHARGEMENT DES DONNEES
# ======================================

print("Chargement des donnees...")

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


# ======================================
# 2. CHARGEMENT DU XGBOOST OPTIMISE
# ======================================

print("\nChargement du modele XGBoost optimise...")

pipeline = joblib.load(
    "models/optuna/xgboost_optuna.joblib"
)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

print("Modele charge !")


# ======================================
# 3. TRANSFORMATION DES DONNEES
# ======================================

print("\nTransformation des donnees...")

X_train_transformed = preprocessor.transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

if hasattr(X_train_transformed, "toarray"):
    X_train_transformed = X_train_transformed.toarray()

if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_train_shap = pd.DataFrame(
    X_train_transformed,
    columns=feature_names
)

X_test_shap = pd.DataFrame(
    X_test_transformed,
    columns=feature_names
)

print("Nombre de features :", len(feature_names))


# ======================================
# 4. CREATION DE SHAP
# ======================================

print("\nCreation du TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Calcul des valeurs SHAP...")

shap_train = explainer(X_train_shap)
shap_test = explainer(X_test_shap)

shap_values_train = np.asarray(shap_train.values)
shap_values_test = np.asarray(shap_test.values)

if shap_values_train.ndim == 3:
    shap_values_train = shap_values_train[:, :, 1]

if shap_values_test.ndim == 3:
    shap_values_test = shap_values_test[:, :, 1]

print("Calcul SHAP termine !")


# ======================================
# 5. DOSSIERS
# ======================================

output_dir = Path("artifacts/final_xgboost")
figures_dir = Path("reports/final_xgboost/figures")

output_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)


# ======================================
# 6. IMPORTANCE GLOBALE
# ======================================

print("\nCreation de l'explication globale...")

importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": np.abs(
        shap_values_train
    ).mean(axis=0)
})

importance = importance.sort_values(
    "mean_abs_shap",
    ascending=False
)

importance.to_csv(
    output_dir / "shap_global_importance.csv",
    index=False
)

shap.summary_plot(
    shap_values_train,
    X_train_shap,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.title("XGBoost optimise - SHAP Global Importance")

plt.savefig(
    figures_dir / "shap_global_bar.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ======================================
# 7. BEESWARM
# ======================================

shap.summary_plot(
    shap_values_train,
    X_train_shap,
    max_display=15,
    show=False
)

plt.title("XGBoost optimise - SHAP Beeswarm")

plt.savefig(
    figures_dir / "shap_beeswarm.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ======================================
# 8. EXPLICATION LOCALE
# ======================================

print("\nCreation de l'explication locale...")

local_explanation = shap_test[0]

shap.plots.waterfall(
    local_explanation,
    max_display=10,
    show=False
)

plt.savefig(
    figures_dir / "shap_local_waterfall.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ======================================
# 9. SAUVEGARDE DE L'EXPLAINER
# ======================================

joblib.dump(
    explainer,
    output_dir / "shap_explainer.joblib"
)


# ======================================
# 10. SAUVEGARDE DES REFERENCES
# ======================================

pd.DataFrame(
    shap_values_train,
    columns=feature_names
).to_csv(
    output_dir / "shap_reference.csv",
    index=False
)

pd.DataFrame(
    shap_values_test,
    columns=feature_names
).to_csv(
    output_dir / "shap_test_values.csv",
    index=False
)


# ======================================
# 11. ENREGISTRER LE SEUIL
# ======================================

with open(
    "artifacts/optuna/xgboost_results.json",
    "r"
) as file:

    tuning_results = json.load(file)

threshold = tuning_results["selected_threshold"]

with open(output_dir / "model_config.json", "w") as file:

    json.dump({
        "model": "XGBoost",
        "threshold": threshold,
        "threshold_objective": "F2",
        "optimization": "Optuna_TPE",
        "explainer": "SHAP TreeExplainer"
    }, file, indent=4)


# ======================================
# 12. TOP 10
# ======================================

print("\n===== TOP 10 SHAP XGBOOST OPTIMISE =====")

print(importance.head(10).to_string(index=False))

print("\nSeuil selectionne :", threshold)

print("\nSHAP termine !")

print("Explainer : artifacts/final_xgboost/")
print("Graphiques : reports/final_xgboost/figures/")
