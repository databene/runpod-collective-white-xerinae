FROM python:3.11-slim

WORKDIR /app
COPY handler.py .
# Milestone 1 (plomberie): image légère runpod seulement, pour valider le
# contrat de bout en bout sur l'endpoint. Les deps lourdes (torch CUDA,
# diffusers, poids HF) arrivent avec le jalon génération réelle.
RUN pip install --no-cache-dir runpod

# Pas de warmup tant que le module modèle n'est pas intégré.
ENV RUNPOD_WARMUP=0
# Jalon 1 en mode simulé (pas de poids HF à télécharger).
ENV I2V_SIMULATED=1
# La fonction est passée directement (le SDK ne résout pas les chaînes "module:attr").
CMD ["python", "-c", "import handler, runpod; runpod.serverless.start({'handler': handler.handler})"]
