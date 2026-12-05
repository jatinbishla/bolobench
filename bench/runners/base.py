"""Runner interface. A runner turns one audio file into text; everything else (metrics, latency, cost) is shared."""

from __future__ import annotations

from typing import Protocol


class Runner(Protocol):
    name: str
    model_id: str
    paid: bool

    def transcribe(self, audio_path: str, record: dict | None = None) -> str: ...

    def cost_usd(self, audio_seconds: float) -> float: ...
