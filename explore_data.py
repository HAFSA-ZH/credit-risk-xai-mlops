
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration
sns.set_theme(style="whitegrid")

# Charger les donnees
df = pd.read_csv("data/german_credit_clean.csv")

# Creer le dossier des graphiques
Path("reports/figures").mkdir(parents=True, exist_ok=True)

numerical_columns = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "people_liable"
]

categorical_columns = [
    col for col in df.columns
    if col not in numerical_columns + ["default"]
]

print("=" * 50)
print("ANALYSE EXPLORATOIRE DU GERMAN CREDIT")
print("=" * 50)

# 1. Distribution de la cible
print("\n1. Distribution de la cible")
print(df["default"].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="default")

plt.title("Distribution du risque de defaut")
plt.xlabel("Defaut (0 = Non, 1 = Oui)")
plt.ylabel("Nombre de clients")

plt.savefig(
    "reports/figures/target_distribution.png",
    bbox_inches="tight"
)
plt.close()

# 2. Statistiques par classe
print("\n2. Moyennes des variables numeriques par classe")

print(
    df.groupby("default")[numerical_columns]
    .mean()
    .round(2)
)

# 3. Distribution des variables numeriques
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

axes = axes.flatten()

for i, col in enumerate(numerical_columns):

    sns.histplot(
        data=df,
        x=col,
        hue="default",
        kde=True,
        ax=axes[i]
    )

    axes[i].set_title(f"Distribution : {col}")

for i in range(len(numerical_columns), len(axes)):
    axes[i].set_visible(False)

plt.tight_layout()

plt.savefig(
    "reports/figures/numeric_distributions.png",
    bbox_inches="tight"
)
plt.close()

# 4. Comparer quelques variables avec le defaut
important_columns = [
    "credit_amount",
    "duration_months",
    "age"
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, col in enumerate(important_columns):

    sns.boxplot(
        data=df,
        x="default",
        y=col,
        ax=axes[i]
    )

    axes[i].set_title(f"{col} selon le defaut")

plt.tight_layout()

plt.savefig(
    "reports/figures/numeric_vs_default.png",
    bbox_inches="tight"
)
plt.close()

# 5. Analyse des variables categorielles
fig, axes = plt.subplots(4, 4, figsize=(20, 16))

axes = axes.flatten()

for i, col in enumerate(categorical_columns):

    sns.countplot(
        data=df,
        x=col,
        hue="default",
        ax=axes[i]
    )

    axes[i].set_title(col)
    axes[i].tick_params(axis="x", rotation=45)

for i in range(len(categorical_columns), len(axes)):
    axes[i].set_visible(False)

plt.tight_layout()

plt.savefig(
    "reports/figures/categorical_distributions.png",
    bbox_inches="tight"
)
plt.close()

# 6. Taux de defaut selon certaines variables
print("\n3. Taux de defaut selon les variables categorielles")

for col in ["checking_account", "credit_history", "purpose", "savings"]:

    print(f"\n--- {col} ---")

    rates = df.groupby(col)["default"].mean() * 100

    print(rates.round(2).sort_values(ascending=False))

print("\nAnalyse terminee !")

print("Graphiques enregistres dans reports/figures/")
