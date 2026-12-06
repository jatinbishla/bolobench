"""Render ${PLACEHOLDER} manifests from config.yaml (no hard-coded project, region or model IDs in the YAML).

    python -m serve.render serve/k8s/deployment.yaml --image <img> --model-path gs://... > rendered.yaml

Values not given on the command line fall back to config-derived defaults. Unresolved placeholders are an error.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from common.config import get, load_config

_PH = re.compile(r"\$\{([A-Z_]+)\}")


def default_values(cfg: dict) -> dict[str, str]:
    project, region = get(cfg, "gcp.project"), get(cfg, "gcp.region")
    repo = get(cfg, "artifact_registry.repo")
    image = f"{region}-docker.pkg.dev/{project}/{repo}/serve:latest"
    return {
        "IMAGE": image,
        "CANARY_IMAGE": image,
        "MODEL_PATH": "/models/current",
        "CANARY_MODEL_PATH": "/models/canary",
        "MODEL_GCS_URI": f"gs://{get(cfg, 'buckets.models')}/serve/h10-int8",
        "CANARY_MODEL_GCS_URI": f"gs://{get(cfg, 'buckets.models')}/serve/h10-int8",
        "CONCURRENCY": "8",
        "COMPUTE_TYPE": "int8_float16",
        "MAX_SCALE": "1",
        "CHAOS_ERROR_RATE": "0",
        "CHAOS_LATENCY_MS": "0",
        "MODEL_ID_STABLE": "stable",
        "MODEL_ID_CANARY": "canary",
        "SERVE_SA_EMAIL": f"bolobench-serve@{project}.iam.gserviceaccount.com",
        "GPU_REGION": get(cfg, "gcp.gpu_region"),
        "PROJECT": project,
        "REGION": region,
    }


def render(text: str, values: dict[str, str]) -> str:
    missing = sorted({m for m in _PH.findall(text) if m not in values})
    if missing:
        raise KeyError(f"unresolved placeholders: {missing}")
    return _PH.sub(lambda m: values[m.group(1)], text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("template")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    vals = default_values(load_config(a.config))
    for kv in a.set:
        k, _, v = kv.partition("=")
        vals[k] = v
    print(render(Path(a.template).read_text(), vals))


if __name__ == "__main__":
    main()
