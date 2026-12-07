
import requests
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/german_credit_clean.csv"

LOG_PATH = BASE_DIR / "monitoring/prediction_logs.csv"

API_URL = "http://127.0.0.1:8000/predict"

N_CLIENTS = 100


# ==========================================
# 2. CHARGER LES DONNEES
# ==========================================

print("Chargement du dataset...")

df = pd.read_csv(DATA_PATH)

# Ne jamais envoyer la variable cible
X = df.drop(columns=["default"])

# Selectionner 100 clients differents
batch = X.sample(
    n=N_CLIENTS,
    random_state=2026
)

print("Clients selectionnes :", len(batch))


# ==========================================
# 3. CONVERTIR LES DONNEES EN JSON
# ==========================================

def convert_row(row):

    payload = {}

    for column, value in row.items():

        if pd.isna(value):
            payload[column] = None

        elif isinstance(value, (np.integer, int)):
            payload[column] = int(value)

        elif isinstance(value, (np.floating, float)):
            payload[column] = float(value)

        else:
            payload[column] = str(value)

    return payload


# ==========================================
# 4. ENVOYER LES REQUETES A FASTAPI
# ==========================================

print("\nEnvoi des clients vers FastAPI...")

success = 0
errors = []

with requests.Session() as session:

    for i, (_, row) in enumerate(batch.iterrows(), start=1):

        payload = convert_row(row)

        try:

            response = session.post(
                API_URL,
                json=payload,
                timeout=60
            )

            if response.status_code == 200:

                success += 1

            else:

                errors.append({
                    "client": i,
                    "status": response.status_code,
                    "response": response.text
                })

        except requests.RequestException as error:

            errors.append({
                "client": i,
                "error": str(error)
            })

        if i % 10 == 0:
            print(
                f"Progression : {i}/{N_CLIENTS} "
                f"| Reussies : {success} "
                f"| Erreurs : {len(errors)}"
            )


# ==========================================
# 5. VERIFIER LES RESULTATS
# ==========================================

print("\n======================================")
print("RESULTAT DE LA SIMULATION")
print("======================================")

print("Clients envoyes :", N_CLIENTS)
print("Predictions reussies :", success)
print("Erreurs :", len(errors))

if LOG_PATH.exists():

    logs = pd.read_csv(LOG_PATH)

    shap_columns = [
        col for col in logs.columns
        if col.startswith("shap__")
    ]

    print("\nFichier de monitoring :")
    print("Dimensions :", logs.shape)
    print("Nombre de features SHAP :", len(shap_columns))
    print("Nombre total de predictions :", len(logs))

if errors:

    print("\nPremieres erreurs :")

    for error in errors[:5]:
        print(error)

if success == N_CLIENTS:

    print("\nSIMULATION TERMINEE AVEC SUCCES !")
