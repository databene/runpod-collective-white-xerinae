FROM python:3.11-slim

WORKDIR /app
COPY handler.py .
# Milestone 1 (plomberie): image légère runpod seulement, pour valider le
# contrat de bout en bout sur l'endpoint. Les deps lourdes (torch CUDA,
# diffusers, poids HF) arrivent avec le jalon génération réelle.
RUN pip install --no-cache-dir runpod

# Pas de warmup tant que le module modèle n'est pas intégré.
ENV RUNPOD_WARMUP=0
CMD ["python", "-c", "import runpod; runpod.serverless.start({'handler': 'handler:handler'})"]
