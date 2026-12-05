# GPU serving image: FastAPI + faster-whisper (CTranslate2). Build context is the repo root.
# The CUDA/cuDNN base tag follows the faster-whisper / CTranslate2 requirement for CUDA 12 + cuDNN 9; confirm the tag
# still exists before the first build (not built in the offline step).
FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY serve/requirements.txt /app/requirements.txt
RUN pip3 install -r requirements.txt

COPY serve/ /app/serve/
# Model weights are NOT baked in: set MODEL_PATH to a mounted/downloaded CTranslate2 directory
# (gs://<models bucket>/... synced by the init step) or a model name.
ENV MODEL_PATH=/models/current COMPUTE_TYPE=int8_float16 DEVICE=cuda LANGUAGE=hi MODEL_ID=bolobench PORT=8080
EXPOSE 8080
RUN useradd -m app && chown -R app /app
USER app
CMD ["sh", "-c", "uvicorn serve.app:app_from_env --factory --host 0.0.0.0 --port ${PORT}"]
