# ---------------------------------------
# 1) Image de base
# ---------------------------------------
FROM python:3.10-slim

# Éviter les prompts interactifs
ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------
# 2) Répertoire de travail dans le conteneur
# ---------------------------------------
WORKDIR /app

# ---------------------------------------
# 3) Copier les fichiers du projet dans l'image
# ---------------------------------------
COPY . /app

# ---------------------------------------
# 4) Installer les dépendances
# ---------------------------------------
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------
# 5) Exposer le port FastAPI
# ---------------------------------------
EXPOSE 8000

# ---------------------------------------
# 6) Lancer le web service FastAPI
#    (modifie app:app selon ton fichier)
# ---------------------------------------
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
