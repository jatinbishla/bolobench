"""Serving API: FastAPI + faster-whisper.

Endpoints
  GET  /healthz      liveness (process is up)
  GET  /readyz       readiness (model loaded) -> 503 until ready
  GET  /metrics      Prometheus text format (requests, errors, latency histogram, in-flight gauge)
  POST /transcribe   multipart `file` (audio) -> {text, duration_s, latency_ms, model}

The model sits behind the `Backend` protocol so tests inject a fake; the real backend (faster-whisper, CTranslate2 int8)
is imported lazily. Config comes from environment variables so the same image runs on GKE and Cloud Run:
  MODEL_PATH (CTranslate2 dir or model name), COMPUTE_TYPE (int8, int8_float16, float16), DEVICE (auto|cuda|cpu),
  LANGUAGE (default hi), MODEL_ID (label reported in responses/metrics), MAX_AUDIO_MB.
"""

from __future__ import annotations

import io
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI, File, HTTPException, Response, UploadFile

LATENCY_BUCKETS_S = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)


class Backend(Protocol):
    model_id: str

    def transcribe(self, audio: bytes) -> tuple[str, float]:
        """Return (text, audio_duration_seconds)."""
        ...


class FasterWhisperBackend:
    def __init__(self, model_path: str, compute_type: str = "int8", device: str = "auto", language: str = "hi",
                 model_id: str | None = None):
        from faster_whisper import WhisperModel

        self.model_id = model_id or model_path
        self.language = language
        self._model = WhisperModel(model_path, device=device, compute_type=compute_type)

    def transcribe(self, audio: bytes) -> tuple[str, float]:
        segments, info = self._model.transcribe(io.BytesIO(audio), language=self.language, task="transcribe", beam_size=5)
        return " ".join(s.text.strip() for s in segments), float(info.duration)


class Metrics:
    """Tiny thread-safe Prometheus-format metrics, no client library needed."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._lock = threading.Lock()
        self.requests = 0
        self.errors = 0
        self.inflight = 0
        self.audio_seconds = 0.0
        self.latency_sum = 0.0
        self.bucket_counts = [0] * (len(LATENCY_BUCKETS_S) + 1)

    def start(self) -> None:
        with self._lock:
            self.inflight += 1

    def finish(self, latency_s: float, audio_s: float, ok: bool) -> None:
        with self._lock:
            self.inflight -= 1
            self.requests += 1
            if not ok:
                self.errors += 1
            self.audio_seconds += audio_s
            self.latency_sum += latency_s
            for i, b in enumerate(LATENCY_BUCKETS_S):
                if latency_s <= b:
                    self.bucket_counts[i] += 1
                    break
            else:
                self.bucket_counts[-1] += 1

    def render(self) -> str:
        m = f'model="{self.model_id}"'
        with self._lock:
            lines = [
                "# TYPE bolobench_requests_total counter",
                f"bolobench_requests_total{{{m}}} {self.requests}",
                "# TYPE bolobench_errors_total counter",
                f"bolobench_errors_total{{{m}}} {self.errors}",
                "# TYPE bolobench_inflight_requests gauge",
                f"bolobench_inflight_requests{{{m}}} {self.inflight}",
                "# TYPE bolobench_audio_seconds_total counter",
                f"bolobench_audio_seconds_total{{{m}}} {self.audio_seconds:.3f}",
                "# TYPE bolobench_request_latency_seconds histogram",
            ]
            cum = 0
            for b, c in zip(LATENCY_BUCKETS_S, self.bucket_counts, strict=False):
                cum += c
                lines.append(f'bolobench_request_latency_seconds_bucket{{{m},le="{b}"}} {cum}')
            cum += self.bucket_counts[-1]
            lines.append(f'bolobench_request_latency_seconds_bucket{{{m},le="+Inf"}} {cum}')
            lines.append(f"bolobench_request_latency_seconds_sum{{{m}}} {self.latency_sum:.6f}")
            lines.append(f"bolobench_request_latency_seconds_count{{{m}}} {self.requests}")
        return "\n".join(lines) + "\n"


def create_app(backend: Backend | None = None, max_audio_mb: float | None = None) -> FastAPI:
    """Build the app. With backend=None the model is loaded on startup from env vars (readyz is 503 until then)."""
    max_bytes = int((max_audio_mb or float(os.environ.get("MAX_AUDIO_MB", "25"))) * 1024 * 1024)
    state: dict = {"backend": backend, "metrics": Metrics(backend.model_id if backend else os.environ.get("MODEL_ID", "unloaded"))}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _load()
        yield

    app = FastAPI(title="BoloBench serve", version="0.1.0", lifespan=lifespan)

    def _load() -> None:
        if state["backend"] is None:
            path = os.environ["MODEL_PATH"]
            state["backend"] = FasterWhisperBackend(
                path, os.environ.get("COMPUTE_TYPE", "int8"), os.environ.get("DEVICE", "auto"),
                os.environ.get("LANGUAGE", "hi"), os.environ.get("MODEL_ID"))
            state["metrics"].model_id = state["backend"].model_id

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(response: Response) -> dict:
        if state["backend"] is None:
            response.status_code = 503
            return {"status": "loading"}
        return {"status": "ready", "model": state["backend"].model_id}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(state["metrics"].render(), media_type="text/plain; version=0.0.4")

    @app.post("/transcribe")
    async def transcribe(file: UploadFile = File(...)) -> dict:  # noqa: B008
        b = state["backend"]
        if b is None:
            raise HTTPException(503, "model not loaded")
        data = await file.read()
        if not data:
            raise HTTPException(400, "empty file")
        if len(data) > max_bytes:
            raise HTTPException(413, "audio too large")
        met: Metrics = state["metrics"]
        met.start()
        t0 = time.perf_counter()
        try:
            text, dur = b.transcribe(data)
        except Exception as e:  # noqa: BLE001
            met.finish(time.perf_counter() - t0, 0.0, ok=False)
            raise HTTPException(500, f"transcription failed: {type(e).__name__}") from e
        lat = time.perf_counter() - t0
        met.finish(lat, dur, ok=True)
        return {"text": text, "duration_s": dur, "latency_ms": lat * 1000.0, "model": b.model_id}

    return app


def app_from_env() -> FastAPI:  # uvicorn serve.app:app_from_env --factory
    return create_app()
