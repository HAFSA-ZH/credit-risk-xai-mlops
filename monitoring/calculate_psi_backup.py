
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

REFERENCE_PATH = (
    BASE_DIR
    / "artifacts/final_xgboost/shap_reference.csv"
)

PRODUCTION_PATH = (
    BASE_DIR
    / "monitoring/prediction_logs.csv"
)

REPORT_DIR = BASE_DIR / "monitoring/reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

N_BINS = 10
EPSILON = 1e-6

print("=" * 60)
print("MONITORING DE LA DERIVE SHAP AVEC PSI")
print("=" * 60)


# ==========================================
# 2. CHARGEMENT DES DONNEES
# ==========================================

print("\nChargement des donnees de reference...")

if not REFERENCE_PATH.exists():
    raise FileNotFoundError(
        f"Fichier de reference introuvable : {REFERENCE_PATH}"
    )

if not PRODUCTION_PATH.exists():
    raise FileNotFoundError(
        f"Fichier de production introuvable : {PRODUCTION_PATH}"
    )

reference_df = pd.read_csv(REFERENCE_PATH)

production_df = pd.read_csv(PRODUCTION_PATH)

print("Reference :", reference_df.shape)
print("Production :", production_df.shape)


# ==========================================
# 3. FILTRER LA VERSION DU MODELE
# ==========================================

if "model_version" in production_df.columns:

    production_df = production_df[
        production_df["model_version"].astype(str) == "2"
    ].copy()

if production_df.empty:

    raise ValueError(
        "Aucune prediction trouvee pour le modele version 2."
    )

print(
    "\nPredictions version 2 :",
    len(production_df)
)


# ==========================================
# 4. IDENTIFIER LES FEATURES SHAP
# ==========================================

reference_features = list(reference_df.columns)

production_features = [
    f"shap__{feature}"
    for feature in reference_features
]

missing_features = [
    feature
    for feature in production_features
    if feature not in production_df.columns
]

if missing_features:

    raise ValueError(
        "Features SHAP manquantes : "
        + str(missing_features)
    )

print(
    "\nNombre de features SHAP :",
    len(reference_features)
)


# ==========================================
# 5. FONCTION DE CREATION DES BINS
# ==========================================

def create_bins(reference_values, n_bins=10):

    reference_values = np.asarray(
        reference_values,
        dtype=float
    )

    minimum = np.min(reference_values)
    maximum = np.max(reference_values)

    # Cas particulier : reference constante
    if minimum == maximum:

        delta = max(
            abs(minimum) * 1e-6,
            1e-6
        )

        return np.array([
            -np.inf,
            minimum - delta,
            minimum + delta,
            np.inf
        ])

    # Utiliser les quantiles de reference
    quantiles = np.linspace(
        0,
        1,
        n_bins + 1
    )

    edges = np.unique(
        np.quantile(reference_values, quantiles)
    )

    # Si les quantiles sont trop repetitifs,
    # utiliser une repartition lineaire.
    if len(edges) < 4:

        edges = np.linspace(
            minimum,
            maximum,
            n_bins + 1
        )

        edges = np.unique(edges)

    # Ajouter les bornes infinies pour traiter
    # les nouvelles valeurs hors de la reference.
    edges[0] = -np.inf
    edges[-1] = np.inf

    return edges


# ==========================================
# 6. FONCTION DE CALCUL PSI
# ==========================================

def calculate_psi(reference, production):

    reference = np.asarray(
        reference,
        dtype=float
    )

    production = np.asarray(
        production,
        dtype=float
    )

    reference = reference[np.isfinite(reference)]
    production = production[np.isfinite(production)]

    if len(reference) == 0 or len(production) == 0:

        raise ValueError(
            "Donnees insuffisantes pour calculer le PSI."
        )

    # Bins definis uniquement sur la reference
    bins = create_bins(reference, N_BINS)

    # Calcul des frequences
    reference_counts, _ = np.histogram(
        reference,
        bins=bins
    )

    production_counts, _ = np.histogram(
        production,
        bins=bins
    )

    # Ajouter un epsilon pour eviter log(0)
    reference_percentages = (
        reference_counts + EPSILON
    ) / (
        reference_counts.sum()
        + EPSILON * len(reference_counts)
    )

    production_percentages = (
        production_counts + EPSILON
    ) / (
        production_counts.sum()
        + EPSILON * len(production_counts)
    )

    # Formule PSI
    psi = np.sum(
        (
            production_percentages
            - reference_percentages
        )
        *
        np.log(
            production_percentages
            / reference_percentages
        )
    )

    return float(psi)


# ==========================================
# 7. CALCULER PSI POUR LES 61 FEATURES
# ==========================================

print("\nCalcul du PSI pour chaque variable SHAP...")

results = []

for reference_feature, production_feature in zip(
    reference_features,
    production_features
):

    ref_values = pd.to_numeric(
        reference_df[reference_feature],
        errors="coerce"
    ).dropna()

    prod_values = pd.to_numeric(
        production_df[production_feature],
        errors="coerce"
    ).dropna()

    psi_value = calculate_psi(
        ref_values,
        prod_values
    )

    if psi_value < 0.10:
        status = "Stable"

    elif psi_value < 0.20:
        status = "Moderate Drift"

    else:
        status = "Significant Drift"

    results.append({

        "feature": reference_feature,

        "psi": psi_value,

        "status": status,

        "reference_mean": float(ref_values.mean()),

        "production_mean": float(prod_values.mean()),

        "reference_std": float(ref_values.std()),

        "production_std": float(prod_values.std()),

        "reference_samples": len(ref_values),

        "production_samples": len(prod_values)

    })

    print(
        f"{reference_feature:<55} "
        f"PSI={psi_value:.4f} "
        f"({status})"
    )


# ==========================================
# 8. CREER LE RAPPORT CSV
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="psi",
    ascending=False
)

report_path = REPORT_DIR / "psi_report.csv"

results_df.to_csv(
    report_path,
    index=False,
    encoding="utf-8"
)

print("\nRapport CSV enregistre :", report_path)


# ==========================================
# 9. STATISTIQUES DE DERIVE
# ==========================================

stable_count = int(
    (results_df["status"] == "Stable").sum()
)

moderate_count = int(
    (results_df["status"] == "Moderate Drift").sum()
)

significant_count = int(
    (results_df["status"] == "Significant Drift").sum()
)

summary = {

    "model": "CreditRiskXGBoost",

    "model_version": "2",

    "reference_samples": len(reference_df),

    "production_samples": len(production_df),

    "features_monitored": len(results_df),

    "stable_features": stable_count,

    "moderate_drift_features": moderate_count,

    "significant_drift_features": significant_count,

    "mean_psi": float(results_df["psi"].mean()),

    "max_psi": float(results_df["psi"].max())

}

summary_path = REPORT_DIR / "psi_summary.json"

with open(summary_path, "w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n===== RESUME DU MONITORING =====")

for key, value in summary.items():

    print(f"{key}: {value}")


# ==========================================
# 10. GRAPHIQUE DES 15 VARIABLES
# ==========================================

top_features = results_df.head(15).sort_values(
    by="psi",
    ascending=True
)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["feature"],
    top_features["psi"]
)

plt.axvline(
    0.10,
    linestyle="--",
    label="Seuil 0.10"
)

plt.axvline(
    0.20,
    linestyle="--",
    label="Seuil 0.20"
)

plt.xlabel("Population Stability Index (PSI)")
plt.ylabel("Variable SHAP")

plt.title("Top 15 des variables selon leur derive SHAP")

plt.legend()

plt.tight_layout()

figure_path = REPORT_DIR / "psi_top_features.png"

plt.savefig(
    figure_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nGraphique enregistre :", figure_path)


# ==========================================
# 11. RESULTAT FINAL
# ==========================================

print("\n" + "=" * 60)
print("MONITORING SHAP TERMINE")
print("=" * 60)

print("\nTop 10 des variables avec le plus de derive :")

print(
    results_df[
        ["feature", "psi", "status"]
    ].head(10).to_string(index=False)
)

print("\nFichiers generes :")

print("1. monitoring/reports/psi_report.csv")

print("2. monitoring/reports/psi_summary.json")

print("3. monitoring/reports/psi_top_features.png")
