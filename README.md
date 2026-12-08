# Credit Risk XAI – Pipeline MLOps explicable

Un projet MLOps de bout en bout dédié à la prédiction du risque de défaut de crédit, intégrant le Machine Learning, SHAP, MLflow, FastAPI, Docker et la surveillance de la dérive des données.

[![Pipeline CI](https://github.com/HAFSA-ZH/credit-risk-xai-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/HAFSA-ZH/credit-risk-xai-mlops/actions/workflows/ci.yml)

## Présentation du projet

Ce projet consiste à développer un pipeline de Machine Learning permettant de prédire le risque de défaut de crédit à partir du jeu de données **UCI German Credit**.

L'objectif n'est pas seulement de produire des prédictions, mais également de comprendre les décisions du modèle grâce à l'explicabilité et de surveiller l'évolution des données et des explications au cours du temps.

## Architecture et technologies utilisées

| Composant | Technologies |
|---|---|
| Jeu de données | UCI German Credit |
| Prétraitement des données | Pandas, Scikit-learn |
| Modèles de Machine Learning | XGBoost, LightGBM |
| Optimisation des hyperparamètres | Optuna |
| Suivi des expériences et registre des modèles | MLflow |
| Explicabilité | SHAP |
| API REST | FastAPI |
| Surveillance de la dérive | Population Stability Index (PSI) |
| Conteneurisation | Docker |
| Tests | Pytest |
| Intégration continue (CI) | GitHub Actions |

## Fonctionnalités principales

- Nettoyage et exploration des données.
- Comparaison de plusieurs modèles de Machine Learning.
- Optimisation des hyperparamètres avec Optuna.
- Suivi des expériences et gestion des versions des modèles avec MLflow.
- Explicabilité globale et locale des prédictions avec SHAP.
- API REST permettant de retourner une prédiction et les trois facteurs SHAP les plus influents.
- Enregistrement des prédictions pour leur suivi.
- Surveillance de la dérive des distributions de données avec PSI.
- Déploiement de l'API dans un conteneur Docker.
- Exécution de tests automatisés et intégration continue.

## Explicabilité du modèle – SHAP

SHAP (SHapley Additive exPlanations) permet de comprendre comment le modèle produit ses prédictions et quels facteurs influencent ses décisions.

### 1. Explicabilité globale

Le graphique d'importance globale présente les variables qui contribuent le plus aux prédictions du modèle sur l'ensemble des observations évaluées.

![Importance globale des variables avec SHAP](reports/final_xgboost/figures/shap_global_bar.png)

### 2. Analyse des contributions des variables

Le graphique SHAP Summary montre l'influence des différentes valeurs des variables sur les prédictions du modèle.

![Graphique SHAP Summary](reports/final_xgboost/figures/shap_beeswarm.png)

### 3. Explicabilité locale

Le graphique Waterfall permet d'expliquer une prédiction individuelle en visualisant la contribution de chaque variable à la décision du modèle.

![Explication locale SHAP Waterfall](reports/final_xgboost/figures/shap_local_waterfall.png)

## Surveillance de la dérive des données – PSI

Le **Population Stability Index (PSI)** est utilisé pour comparer les distributions des variables entre les données de référence et les données observées.

Le pipeline de surveillance génère des rapports permettant d'identifier les changements potentiels dans les données.

### Visualisation de la dérive

![Surveillance de la dérive avec PSI](monitoring/reports/psi_top_features_drift.png)

La détection d'une dérive constitue un signal de surveillance. Elle ne signifie pas automatiquement que les performances du modèle ont diminué. Une évaluation supplémentaire sur des données étiquetées est nécessaire pour vérifier cette hypothèse.

## API REST – FastAPI

L'application expose les endpoints suivants :

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/` | Page d'accueil de l'API |
| GET | `/health` | Vérification de l'état de l'API |
| GET | `/model-info` | Informations sur le modèle chargé |
| GET | `/sample` | Exemple de données d'entrée |
| POST | `/predict` | Prédiction du risque de défaut et explication du résultat |

**Documentation interactive :** `http://localhost:8000/docs`

## Déploiement avec Docker

### 1. Construire l'image Docker

```bash
docker build -t credit-risk-xai-api:1.0 .
```

### 2. Lancer le conteneur

Le serveur MLflow doit être accessible et le modèle doit être enregistré dans le registre MLflow.

```bash
docker run -d --name credit-risk-xai-api \
  -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  -e MODEL_VERSION=4 \
  -v ./monitoring:/app/monitoring \
  credit-risk-xai-api:1.0
```

L'API est ensuite accessible à l'adresse :

`http://localhost:8000/docs`

## Exécution des tests

Pour lancer les tests automatisés :

```bash
python -m pytest -v
```

Les tests d'intégration de l'API nécessitent un serveur MLflow configuré ainsi qu'un modèle enregistré et accessible.

## Intégration continue – GitHub Actions

Le workflow GitHub Actions automatise plusieurs vérifications à chaque push ou pull request vers les branches `main` ou `master`.

Les étapes exécutées sont :

- Récupération du code source.
- Installation de Python et des dépendances nécessaires.
- Exécution des tests unitaires du module PSI.
- Vérification de la syntaxe du code Python.
- Construction de l'image Docker.

Le statut du workflow est consultable directement depuis le dépôt GitHub grâce au badge CI situé en haut de ce README.

## Structure du projet

```text
credit-risk-xai-mlops/
├── app.py
├── Dockerfile
├── requirements.txt
├── requirements-docker.txt
├── data/
├── monitoring/
│   ├── calculate_psi.py
│   ├── psi_utils.py
│   └── reports/
├── reports/
│   └── final_xgboost/
│       └── figures/
├── tests/
└── .github/
    └── workflows/
        └── ci.yml
```

## Limites et précautions

Ce projet est réalisé dans un cadre académique et constitue une démonstration technique.

Il n'est pas destiné à être utilisé directement pour prendre des décisions réelles d'octroi de crédit sans validations supplémentaires, notamment :

- La calibration des probabilités.
- L'évaluation de l'équité du modèle.
- L'analyse des biais potentiels.
- La validation des performances sur des données réelles.
- La mise en place d'une gouvernance adaptée.