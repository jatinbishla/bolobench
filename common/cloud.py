"""Thin wrappers around every cloud call. Tests mock these classes; nothing else imports cloud SDKs.

Heavy/cloud SDKs are imported lazily inside methods so `make test` needs none of them.
All identifiers (project, region, model, bucket) are passed in from config.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class SttClient:
    """Speech-to-Text v2 (Chirp) synchronous recognise."""

    def __init__(self, project: str, location: str, model: str, language_codes: list[str]):
        self.project, self.location, self.model, self.language_codes = project, location, model, language_codes

    def recognize(self, audio_path: str | Path) -> str:
        from google.api_core.client_options import ClientOptions
        from google.cloud.speech_v2 import SpeechClient
        from google.cloud.speech_v2.types import cloud_speech

        endpoint = (
            "speech.googleapis.com" if self.location == "global" else f"{self.location}-speech.googleapis.com"
        )
        client = SpeechClient(client_options=ClientOptions(api_endpoint=endpoint))
        config = cloud_speech.RecognitionConfig(
            auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
            language_codes=self.language_codes,
            model=self.model,
        )
        request = cloud_speech.RecognizeRequest(
            recognizer=f"projects/{self.project}/locations/{self.location}/recognizers/_",
            config=config,
            content=Path(audio_path).read_bytes(),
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

    def __init__(self, project: str, location: str, model: str):
        self.project, self.location, self.model = project, location, model

    def transcribe(self, audio_path: str | Path, mime_type: str = "audio/wav") -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(vertexai=True, project=self.project, location=self.location)
        part = types.Part.from_bytes(data=Path(audio_path).read_bytes(), mime_type=mime_type)
        resp = client.models.generate_content(model=self.model, contents=[self.PROMPT, part])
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
