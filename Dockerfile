
FROM python:3.14.10-slim

# Configuration Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Bibliotheques systeme necessaires a XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Repertoire de travail
WORKDIR /app

# Installer les dependances
COPY requirements-docker.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-docker.txt

# Copier l'application et le dataset de reference
COPY app.py .
RUN mkdir -p data monitoring

COPY data/german_credit_clean.csv data/

# Port FastAPI
EXPOSE 8000

# Lancer FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
