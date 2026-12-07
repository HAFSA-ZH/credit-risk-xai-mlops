
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

# 1. Télécharger le dataset officiel UCI
print("Telechargement du German Credit Dataset...")

dataset = fetch_ucirepo(id=144)

# 2. Recuperer les variables explicatives
X = dataset.data.features

# 3. Recuperer la variable cible
y = dataset.data.targets

# 4. Combiner les donnees
df = pd.concat([X, y], axis=1)

# 5. Creer le dossier data si necessaire
Path("data").mkdir(exist_ok=True)

# 6. Enregistrer le dataset
output_path = Path("data") / "german_credit.csv"
df.to_csv(output_path, index=False)

# 7. Afficher les informations
print("\nTelechargement termine !")
print("Dimensions :", df.shape)

print("\nNoms des colonnes :")
print(df.columns.tolist())

print("\nDistribution de la variable cible :")
print(df[y.columns[0]].value_counts())

print("\nApercu des donnees :")
print(df.head())

print("\nFichier enregistre :", output_path)
