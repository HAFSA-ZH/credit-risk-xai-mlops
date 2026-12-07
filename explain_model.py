
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split


# ========================================
# 1. CHARGER LES DONNEES
# ========================================

print("Chargement des donnees...")

df = pd.read_csv("data/german_credit_clean.csv")

X = df.drop(columns=["default"])
y = df["default"]

# Reproduire exactement la separation de train.py
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ========================================
# 2. CHARGER LE MODELE
# ========================================

print("\nChargement du modele...")

pipeline = joblib.load(
    "models/credit_risk_pipeline.joblib"
)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

print("Modele charge !")


# ========================================
# 3. TRANSFORMER LES DONNEES
# ========================================

print("\nTransformation des donnees...")

X_train_transformed = preprocessor.transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

# Transformer les matrices creuses en matrices denses
if hasattr(X_train_transformed, "toarray"):
    X_train_transformed = X_train_transformed.toarray()

if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

# Recuperer les noms des nouvelles variables
feature_names = preprocessor.get_feature_names_out()

# Creer des DataFrames lisibles pour SHAP
X_train_shap = pd.DataFrame(
    X_train_transformed,
    columns=feature_names
)

X_test_shap = pd.DataFrame(
    X_test_transformed,
    columns=feature_names
)

print("Nombre de features apres encodage :", len(feature_names))


# ========================================
# 4. CREER L'EXPLAINER SHAP
# ========================================

print("\nCreation de SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Explainer cree !")


# ========================================
# 5. EXPLICABILITE GLOBALE
# ========================================

print("\nCalcul des explications globales...")

shap_train = explainer(X_train_shap)
shap_test = explainer(X_test_shap)

shap_values_train = np.asarray(shap_train.values)
shap_values_test = np.asarray(shap_test.values)

# Gerer eventuellement une sortie avec deux classes
if shap_values_train.ndim == 3:
    shap_values_train = shap_values_train[:, :, 1]

if shap_values_test.ndim == 3:
    shap_values_test = shap_values_test[:, :, 1]

print("Explications calculees !")


# Creer les dossiers
Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)

Path("artifacts").mkdir(exist_ok=True)


# ========================================
# 6. GRAPHIQUE GLOBAL : BAR PLOT
# ========================================

print("\nCreation du graphique global...")

shap.summary_plot(
    shap_values_train,
    X_train_shap,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.title("Importance globale des variables - SHAP")

plt.savefig(
    "reports/figures/shap_global_bar.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ========================================
# 7. GRAPHIQUE GLOBAL : BEESWARM
# ========================================

shap.summary_plot(
    shap_values_train,
    X_train_shap,
    max_display=15,
    show=False
)

plt.title("SHAP Summary Plot")

plt.savefig(
    "reports/figures/shap_beeswarm.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ========================================
# 8. EXPLICABILITE LOCALE
# ========================================

print("\nExplication d'un client de test...")

local_explanation = shap_test[0]

shap.plots.waterfall(
    local_explanation,
    max_display=10,
    show=False
)

plt.savefig(
    "reports/figures/shap_local_waterfall.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ========================================
# 9. IMPORTANCE GLOBALE EN CSV
# ========================================

importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": np.abs(shap_values_train).mean(axis=0)
})

importance = importance.sort_values(
    by="mean_abs_shap",
    ascending=False
)

importance.to_csv(
    "artifacts/shap_global_importance.csv",
    index=False
)


# ========================================
# 10. SAUVEGARDER LES SHAP DE REFERENCE
# ========================================

shap_reference = pd.DataFrame(
    shap_values_train,
    columns=feature_names
)

shap_reference.to_csv(
    "artifacts/shap_reference.csv",
    index=False
)

# Sauvegarder egalement les valeurs SHAP du test
pd.DataFrame(
    shap_values_test,
    columns=feature_names
).to_csv(
    "artifacts/shap_test_values.csv",
    index=False
)


# ========================================
# 11. AFFICHER LES TOP 10
# ========================================

print("\n===== TOP 10 DES VARIABLES SHAP =====")

print(importance.head(10).to_string(index=False))

print("\nExplicabilite SHAP terminee !")

print("\nGraphiques disponibles dans reports/figures/")
print("Donnees SHAP disponibles dans artifacts/")
