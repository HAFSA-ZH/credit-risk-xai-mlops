
import requests
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/german_credit_clean.csv"

API_URL = "http://127.0.0.1:8000/predict"

N_CLIENTS = 100

print("=" * 55)
print("SIMULATION D'UNE DERIVE DES DONNEES")
print("=" * 55)


# ==========================================
# 2. CHARGER LES DONNEES
# ==========================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["default"])

batch = X.sample(
    n=N_CLIENTS,
    random_state=2027
).copy()

print("\nClients selectionnes :", len(batch))


# ==========================================
# 3. CREER UN SCENARIO DE DERIVE
# ==========================================

# Changer volontairement le motif du credit
batch["purpose"] = "A40"

# Augmenter les durees de credit de 40 %
batch["duration_months"] = np.minimum(
    np.ceil(batch["duration_months"] * 1.4),
    72
).astype(int)

# Augmenter les montants de credit de 30 %
batch["credit_amount"] = np.minimum(
    np.ceil(batch["credit_amount"] * 1.3),
    18424
).astype(int)

print("\nScenario de derive cree !")

print("Motif de credit : A40 pour tous les clients")

print(
    "Duree moyenne :",
    round(batch["duration_months"].mean(), 2)
)

print(
    "Montant moyen :",
    round(batch["credit_amount"].mean(), 2)
)


# ==========================================
# 4. ENVOI VERS FASTAPI
# ==========================================

success = 0
errors = []

print("\nEnvoi des clients vers FastAPI...")

with requests.Session() as session:

    for i, (_, row) in enumerate(
        batch.iterrows(), start=1
    ):

        payload = {}

        for col, value in row.items():

            if pd.isna(value):
                payload[col] = None

            elif isinstance(value, (np.integer, int)):
                payload[col] = int(value)

            elif isinstance(value, (np.floating, float)):
                payload[col] = float(value)

            else:
                payload[col] = str(value)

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
                    "detail": response.text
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
# 5. RESULTATS
# ==========================================

print("\n" + "=" * 55)
print("RESULTAT DE LA SIMULATION")
print("=" * 55)

print("Clients envoyes :", N_CLIENTS)
print("Predictions reussies :", success)
print("Erreurs :", len(errors))

if errors:

    print("\nPremieres erreurs :")

    for error in errors[:5]:
        print(error)

if success == N_CLIENTS:

    print("\nSIMULATION DE DERIVE TERMINEE !")
