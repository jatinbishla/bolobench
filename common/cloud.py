"""Thin wrappers around every cloud call. Tests mock these classes; nothing else imports cloud SDKs.

Heavy/cloud SDKs are imported lazily inside methods so `make test` needs none of them.
All identifiers (project, region, model, bucket) are passed in from config.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def audio_bytes(path: str | Path) -> tuple[bytes, str]:
    """Lossless FLAC re-encode of a WAV before upload: halves the bytes on a slow uplink and decodes to identical samples.

    Falls back to the original bytes (WAV) if ffmpeg is missing or fails.
    """
    import subprocess

    from data.audio import ffmpeg_exe

    sibling = Path(path).with_suffix(".flac")
    if sibling.exists():  # pre-encoded by data.flac_cache: forking ffmpeg inside a gRPC process can deadlock
        return sibling.read_bytes(), "audio/flac"
    try:
        out = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(path), "-c:a", "flac", "-compression_level", "8", "-f", "flac", "-"],
                             check=True, capture_output=True).stdout
        if out:
            return out, "audio/flac"
    except (RuntimeError, subprocess.CalledProcessError, OSError):
        pass
    return Path(path).read_bytes(), "audio/wav"


class SttClient:
    """Speech-to-Text v2 (Chirp) synchronous recognise."""

    def __init__(self, project: str, location: str, model: str, language_codes: list[str]):
        self.project, self.location, self.model, self.language_codes = project, location, model, language_codes
        self._client = None

    def _speech_client(self):
        if self._client is None:  # one client per instance: creating one per call costs seconds each
            from google.api_core.client_options import ClientOptions
            from google.cloud.speech_v2 import SpeechClient

            endpoint = (
                "speech.googleapis.com" if self.location == "global" else f"{self.location}-speech.googleapis.com"
            )
            self._client = SpeechClient(client_options=ClientOptions(api_endpoint=endpoint))
        return self._client

    def recognize(self, audio_path: str | Path) -> str:
        from google.cloud.speech_v2.types import cloud_speech

        client = self._speech_client()
        config = cloud_speech.RecognitionConfig(
            auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
            language_codes=self.language_codes,
            model=self.model,
        )
        request = cloud_speech.RecognizeRequest(
            recognizer=f"projects/{self.project}/locations/{self.location}/recognizers/_",
            config=config,
            content=audio_bytes(audio_path)[0],
        )
        response = client.recognize(request=request)
        return " ".join(r.alternatives[0].transcript.strip() for r in response.results if r.alternatives)


class GeminiClient:
    """Gemini audio input through google-genai on Vertex AI."""

    PROMPT = (
        "Transcribe this audio verbatim. The speaker mixes Hindi and English (Hinglish). "
        "Write Hindi words in Devanagari and English words in Latin script, exactly as spoken. "
        "Output only the transcript, no commentary."
    )

    def __init__(self, project: str, location: str, model: str, thinking_level: str | None = None):
        self.project, self.location, self.model, self.thinking_level = project, location, model, thinking_level
        self._client = None
        self.last_usage: dict = {}  # token counts of the most recent call (per thread is not guaranteed)

    def transcribe(self, audio_path: str | Path, mime_type: str = "audio/wav") -> str:
        from google import genai
        from google.genai import types

        if self._client is None:
            self._client = genai.Client(vertexai=True, project=self.project, location=self.location)
        data, mime_type = audio_bytes(audio_path)
        part = types.Part.from_bytes(data=data, mime_type=mime_type)
        cfg = None
        if self.thinking_level:
            cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level))
        resp = self._client.models.generate_content(model=self.model, contents=[self.PROMPT, part], config=cfg)
        u = resp.usage_metadata
        self.last_usage = {"prompt": getattr(u, "prompt_token_count", 0) or 0,
                           "output": getattr(u, "candidates_token_count", 0) or 0,
                           "thoughts": getattr(u, "thoughts_token_count", 0) or 0}
        return (resp.text or "").strip()


class BigQueryLoader:
    def __init__(self, project: str, dataset: str, table: str):
        self.project, self.dataset, self.table = project, dataset, table

    @property
    def table_id(self) -> str:
        return f"{self.project}.{self.dataset}.{self.table}"

    def insert_rows(self, rows: list[dict[str, Any]]) -> list[Any]:
        from google.cloud import bigquery

        client = bigquery.Client(project=self.project)
        return client.insert_rows_json(self.table_id, rows)


class GcsClient:
    def __init__(self, project: str):
        self.project = project

    def upload(self, local_path: str | Path, bucket: str, blob_name: str) -> str:
        from google.cloud import storage

        client = storage.Client(project=self.project)
        client.bucket(bucket).blob(blob_name).upload_from_filename(str(local_path))
        return f"gs://{bucket}/{blob_name}"


class VertexClient:
    """Vertex AI custom jobs and pipeline jobs."""

    def __init__(self, project: str, region: str, staging_bucket: str):
        self.project, self.region, self.staging_bucket = project, region, staging_bucket

    def _init(self):
        from google.cloud import aiplatform

        aiplatform.init(project=self.project, location=self.region, staging_bucket=f"gs://{self.staging_bucket}")
        return aiplatform

    def run_custom_job(self, display_name: str, worker_pool_specs: list[dict[str, Any]]) -> str:
        ai = self._init()
        job = ai.CustomJob(display_name=display_name, worker_pool_specs=worker_pool_specs)
        job.run()
        return job.resource_name

    def submit_pipeline(self, display_name: str, template_path: str, parameter_values: dict[str, Any]) -> str:
        ai = self._init()
        job = ai.PipelineJob(
            display_name=display_name, template_path=template_path, parameter_values=parameter_values
        )
        job.submit()
        return job.resource_name
