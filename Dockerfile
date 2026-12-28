FROM python:3.11-slim

WORKDIR /app
COPY handler.py i2v_models.py output.py requirements.txt ./
# ffmpeg is what packs the generated frames into an h264 mp4.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir -r requirements.txt

# Warmup stays off until the first CUDA image build confirms weight download
# times; the deployed image runs simulated so the endpoint contract holds.
ENV RUNPOD_WARMUP=0
ENV I2V_SIMULATED=1
# La fonction est passée directement (le SDK ne résout pas les chaînes "module:attr").
CMD ["python", "-c", "import handler, runpod; runpod.serverless.start({'handler': handler.handler})"]
