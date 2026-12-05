"""Cost per audio hour from configured prices (inputs, not facts: see config.yaml prices.verified)."""

from __future__ import annotations


def cost_per_audio_hour(instance_usd_per_hour: float, audio_seconds_per_wall_second: float, instances: int = 1) -> float:
    """USD to transcribe one hour of audio.

    `audio_seconds_per_wall_second` is the measured throughput (x real time) of ONE instance at the chosen concurrency.
    An instance that runs 20x real time turns one wall-hour into 20 audio-hours, so one audio-hour costs price/20.
    `instances` scales both cost and throughput, so it cancels; it is accepted to document the setup being priced.
    """
    if audio_seconds_per_wall_second <= 0:
        return float("inf")
    return instance_usd_per_hour / audio_seconds_per_wall_second


def instances_for_concurrency(streams: int, streams_per_instance: int) -> int:
    return -(-streams // max(1, streams_per_instance))  # ceil division


def monthly_cost(instance_usd_per_hour: float, instances: int, hours_per_day: float = 24.0, days: int = 30) -> float:
    return instance_usd_per_hour * instances * hours_per_day * days
