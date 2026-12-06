"""Concrete runners. Cloud calls go through common.cloud wrappers; local Whisper is an optional dependency."""

from __future__ import annotations

from pathlib import Path

from common.cloud import GeminiClient, SttClient
from common.config import get
from common.costguard import audio_minutes_cost


class MockRunner:
    """Offline runner: returns record['mock_hyp'] (synthetic sample only)."""

    name, model_id, paid = "mock", "mock", False

    def transcribe(self, audio_path: str, record: dict | None = None) -> str:
        if not record or "mock_hyp" not in record:
            raise ValueError("mock runner needs records with 'mock_hyp' (the synthetic sample)")
        return record["mock_hyp"]

    def cost_usd(self, audio_seconds: float) -> float:
        return 0.0


class ChirpRunner:
    paid = True

    def __init__(self, client: SttClient, usd_per_minute: float):
        self.client, self.usd_per_minute = client, usd_per_minute
        self.name, self.model_id = "chirp", client.model

    def transcribe(self, audio_path: str, record: dict | None = None) -> str:
        return self.client.recognize(audio_path)

    def cost_usd(self, audio_seconds: float) -> float:
        return audio_minutes_cost(audio_seconds, self.usd_per_minute)


class GeminiRunner:
    paid = True

    def __init__(self, client: GeminiClient, usd_per_minute: float):
        self.client, self.usd_per_minute = client, usd_per_minute
        self.name, self.model_id = "gemini", client.model

    def transcribe(self, audio_path: str, record: dict | None = None) -> str:
        return self.client.transcribe(audio_path)

    def cost_usd(self, audio_seconds: float) -> float:
        return audio_minutes_cost(audio_seconds, self.usd_per_minute)


def _decode_16k(path: str):
    """Decode any audio file to 16 kHz mono float32 with ffmpeg (faster-whisper's own PyAV decoder is skipped)."""
    import subprocess

    import numpy as np

    from data.audio import ffmpeg_exe

    raw = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


class WhisperLocalRunner:
    """faster-whisper on this machine (optional dependency: pip install faster-whisper). Free, so unguarded."""

    paid = False

    def __init__(self, size: str = "base", compute_type: str = "int8", device: str = "auto", model=None, cpu_threads: int = 0,
                 beam_size: int = 5, temperature: float | list[float] | None = None):
        self.name, self.model_id = f"whisper-{size}", f"faster-whisper/{size}/{compute_type}"
        self._model = model
        self._args = (size, device, compute_type)
        self._cpu_threads = cpu_threads
        self._decode = {"beam_size": beam_size, **({"temperature": temperature} if temperature is not None else {})}

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            size, device, compute_type = self._args
            self._model = WhisperModel(size, device=device, compute_type=compute_type, cpu_threads=self._cpu_threads)
        return self._model

    def transcribe(self, audio_path: str, record: dict | None = None) -> str:
        segments, _ = self._load().transcribe(_decode_16k(audio_path), language="hi", task="transcribe", **self._decode)
        return " ".join(s.text.strip() for s in segments)

    def cost_usd(self, audio_seconds: float) -> float:
        return 0.0


class ServedRunner:
    """Fine-tuned model (or any model) behind the serve API: POST {endpoint}/transcribe (multipart file)."""

    paid = False  # compute cost is measured by the load test, not per request

    def __init__(self, endpoint: str, name: str = "finetuned", model_id: str = "served", client=None):
        self.endpoint, self.name, self.model_id = endpoint.rstrip("/"), name, model_id
        self._client = client

    def _http(self):
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=120.0)
        return self._client

    def transcribe(self, audio_path: str, record: dict | None = None) -> str:
        with open(audio_path, "rb") as f:
            r = self._http().post(f"{self.endpoint}/transcribe", files={"file": (Path(audio_path).name, f, "audio/wav")})
        r.raise_for_status()
        return r.json()["text"]

    def cost_usd(self, audio_seconds: float) -> float:
        return 0.0


def build_runner(name: str, cfg: dict, **overrides):
    """Create a runner from config.yaml. `name` is mock | chirp | gemini | whisper_<size> | finetuned."""
    if name == "mock":
        return MockRunner()
    if name == "chirp":
        c = get(cfg, "models.chirp")
        client = SttClient(get(cfg, "gcp.project"), get(cfg, "gcp.speech_location"), c["model"], c["language_codes"])
        return ChirpRunner(overrides.get("client", client), get(cfg, "prices.chirp_usd_per_audio_minute"))
    if name == "gemini":
        g = get(cfg, "models.gemini")
        client = GeminiClient(get(cfg, "gcp.project"), g["location"], g["model"])
        return GeminiRunner(overrides.get("client", client), get(cfg, "prices.gemini_usd_per_audio_minute"))
    if name.startswith("whisper_"):
        return WhisperLocalRunner(size=name.split("_", 1)[1], model=overrides.get("model"))
    if name == "finetuned":
        return ServedRunner(overrides.get("endpoint", get(cfg, "models.finetuned.endpoint")), client=overrides.get("client"))
    raise KeyError(f"unknown runner: {name}")
