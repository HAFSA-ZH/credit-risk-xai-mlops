
import pandas as pd
from pathlib import Path

# 1. Charger les donnees
df = pd.read_csv("data/german_credit.csv")

print("Dataset original :", df.shape)

# 2. Renommer les colonnes
column_names = {
    "Attribute1": "checking_account",
    "Attribute2": "duration_months",
    "Attribute3": "credit_history",
    "Attribute4": "purpose",
    "Attribute5": "credit_amount",
    "Attribute6": "savings",
    "Attribute7": "employment",
    "Attribute8": "installment_rate",
    "Attribute9": "personal_status",
    "Attribute10": "other_debtors",
    "Attribute11": "residence_since",
    "Attribute12": "property",
    "Attribute13": "age",
    "Attribute14": "other_plans",
    "Attribute15": "housing",
    "Attribute16": "existing_credits",
    "Attribute17": "job",
    "Attribute18": "people_liable",
    "Attribute19": "telephone",
    "Attribute20": "foreign_worker",
    "class": "original_class"
}

df = df.rename(columns=column_names)

# 3. Transformer la variable cible
# 1 = Bon risque -> 0
# 2 = Mauvais risque -> 1

df["default"] = df["original_class"].map({
    1: 0,
    2: 1
})

# Verifier la transformation
if df["default"].isna().any():
    raise ValueError("Valeurs inattendues dans la variable cible.")

# Supprimer l'ancienne cible
df = df.drop(columns=["original_class"])

# 4. Verifier les donnees manquantes
print("\nValeurs manquantes :")
print(df.isnull().sum().sum())

# 5. Verifier les doublons
print("\nNombre de doublons :", df.duplicated().sum())

# 6. Definir les variables numeriques
numerical_columns = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "people_liable"
]

# 7. Variables categorielles
categorical_columns = [
    col for col in df.columns
    if col not in numerical_columns + ["default"]
]

# 8. Afficher les informations
print("\nVariables numeriques :")
print(numerical_columns)

print("\nVariables categorielles :")
print(categorical_columns)

print("\nStatistiques numeriques :")
print(df[numerical_columns].describe())

print("\nDistribution de la cible :")
print(df["default"].value_counts())

print("\nPourcentages de la cible :")
print(df["default"].value_counts(normalize=True) * 100)

# 9. Enregistrer le dataset prepare
Path("data").mkdir(exist_ok=True)

df.to_csv(
    "data/german_credit_clean.csv",
    index=False
)

print("\nDataset prepare et enregistre !")
print("Dimensions finales :", df.shape)
