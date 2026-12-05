"""Register a gated model in the Vertex AI Model Registry (cloud call; dry-run unless --execute)."""

from __future__ import annotations

import argparse

from common.config import get, load_config


def build_upload_args(cfg: dict, model_dir_gcs: str, version_label: str, image: str) -> dict:
    return {
        "display_name": f"bolobench-{version_label}",
        "artifact_uri": model_dir_gcs,
        "serving_container_image_uri": image,
        "labels": {"project": "bolobench", "version": version_label.replace(".", "-")},
        "project": get(cfg, "gcp.project"),
        "location": get(cfg, "gcp.region"),
    }


def register(args: dict, execute: bool = False, uploader=None) -> str:
    if not execute:
        print("dry run: would upload model", args)
        return "dry-run"
    if uploader is None:
        from google.cloud import aiplatform

        uploader = aiplatform.Model.upload
    model = uploader(**{k: v for k, v in args.items() if k not in ("project", "location")})
    return model.resource_name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="gs:// path of the CTranslate2 model directory")
    ap.add_argument("--version", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    print(register(build_upload_args(cfg, a.model_dir, a.version, a.image), a.execute))


if __name__ == "__main__":
    main()
