# GPU image: FastAPI + faster-whisper (CTranslate2), plus bench/, common/, loadtest/ so the SAME image also runs the R3
# benchmark and the P1/P2 load drivers as Cloud Run jobs. Build context is the repo root (see serve/cloudbuild.yaml).
# Base: CUDA 12.6.3 + cuDNN 9 on Ubuntu 24.04 (Python 3.12, required by the numpy pin in serve/requirements.txt; the old
# 12.3.2/ubuntu22.04 tag exists but ships Python 3.10, so `pip install numpy==2.5.5` would fail). Both tags verified on
# Docker Hub 2026-12-06. ctranslate2 >= 4.5 wants CUDA 12 + cuDNN 9. Cloud Run's L4 driver is a 535-series (CUDA 12.2)
# driver: CUDA 12.x runtimes run on it through minor-version compatibility, which R3 step 0 checks on a real L4.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ffmpeg \
    && rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/venv

WORKDIR /app
COPY serve/requirements.txt /app/requirements.txt
RUN pip install -r requirements.txt

COPY serve/ /app/serve/
COPY bench/ /app/bench/
COPY common/ /app/common/
COPY scripts/ /app/scripts/
COPY loadtest/ /app/loadtest/
COPY config.yaml /app/config.yaml
# Model weights are NOT baked in: MODEL_GCS_URI (gs://<models bucket>/serve/...) is downloaded to MODEL_PATH on start-up,
# or MODEL_PATH can point at a mounted CTranslate2 directory.
ENV MODEL_PATH=/models/current COMPUTE_TYPE=int8_float16 DEVICE=cuda LANGUAGE=hi MODEL_ID=bolobench PORT=8080
EXPOSE 8080
RUN useradd -m app && mkdir -p /models && chown -R app /app /models
USER app
CMD ["sh", "-c", "uvicorn serve.app:app_from_env --factory --host 0.0.0.0 --port ${PORT}"]
