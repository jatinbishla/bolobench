"""Vertex AI custom-job twin of the Colab notebook: runs train.lora_whisper in the train container on one L4.

    python -m train.vertex_job --hours 20                 # prints spec + cost estimate, submits nothing
    python -m train.vertex_job --hours 20 --execute       # submit (needs gcloud auth; refuses > $25 without --approve)

Only used if the free Colab T4 is not enough (PLAN.md section 6). The cost estimate is a heuristic for the guard, not a
quote: Whisper-small LoRA at roughly 10 h of audio per L4-hour per epoch is an assumption to replace with a measured
number after the first Colab run.
"""

from __future__ import annotations

import argparse

from common import costguard
from common.config import get, load_config

AUDIO_HOURS_PER_GPU_HOUR_PER_EPOCH = 10.0  # ASSUMPTION, replace with measured throughput


def estimate(cfg: dict, hours: float, epochs: int) -> costguard.CostEstimate:
    gpu_h = hours * epochs / AUDIO_HOURS_PER_GPU_HOUR_PER_EPOCH + 0.25  # + startup/eval
    usd = costguard.gpu_hours_cost(gpu_h, get(cfg, "prices.vertex_l4_usd_per_hour"))
    return costguard.CostEstimate(
        f"Vertex custom job ({hours:g} h audio x {epochs} epochs)", usd,
        [f"~{gpu_h:.1f} L4 GPU-hours at ${get(cfg, 'prices.vertex_l4_usd_per_hour')}/h (prices verified: "
         f"{get(cfg, 'prices.verified')})"])


def worker_pool_specs(cfg: dict, hours: float, epochs: int, version: str) -> list[dict]:
    project, region = get(cfg, "gcp.project"), get(cfg, "gcp.region")
    image = f"{region}-docker.pkg.dev/{project}/{get(cfg, 'artifact_registry.repo')}/train:latest"
    data_bucket, model_bucket = get(cfg, "buckets.data"), get(cfg, "buckets.models")
    # /gcs/<bucket> is the Cloud Storage FUSE mount Vertex provides inside custom jobs.
    return [{
        "machine_spec": {"machine_type": "g2-standard-8", "accelerator_type": "NVIDIA_L4", "accelerator_count": 1},
        "replica_count": 1,
        "container_spec": {
            "image_uri": image,
            "command": ["python", "-m", "train.lora_whisper"],
            "args": ["--manifest", f"/gcs/{data_bucket}/manifests/manifest.jsonl", "--hours", str(hours),
                     "--epochs", str(epochs), "--output", f"/gcs/{model_bucket}/runs/{version}/adapter"],
        },
    }]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--version", default="dev")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--config", default=None)
    costguard.add_args(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)
    costguard.enforce(estimate(cfg, a.hours, a.epochs), a.approve, get(cfg, "cost.max_usd_without_approve"))
    specs = worker_pool_specs(cfg, a.hours, a.epochs, a.version)
    if not a.execute:
        print("dry run: would submit worker_pool_specs:", specs)
        return
    from common.cloud import VertexClient

    print(VertexClient(get(cfg, "gcp.project"), get(cfg, "gcp.region"), get(cfg, "buckets.models")).run_custom_job(
        f"bolobench-train-{a.version}", specs))


if __name__ == "__main__":
    main()
