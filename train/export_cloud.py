"""Cloud entry point for the merge + CTranslate2 export: adapter in GCS -> three exported variants in GCS (CPU only).

    python -m train.export_cloud --adapter gs://bolobench-bolobench-models/adapters/h10 \\
        --out gs://bolobench-bolobench-models/serve --name h10 --variants int8 int8_float16 float16

Runs inside Cloud Build (train/cloudbuild_export.yaml). The adapter is merged ONCE into whisper-small (downloaded from
Hugging Face inside the cloud, ~1 GB, never through a laptop), saved as an HF checkpoint, then converted once per
quantization. Outputs gs://.../serve/<name>-<variant>/ (model.bin, config.json, vocabulary, tokenizer.json,
preprocessor_config.json), which serve/app.py downloads through MODEL_GCS_URI.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from train.export_int8 import build_convert_cmd, merge_adapter


def _split(uri: str) -> tuple[str, str]:
    bucket, _, prefix = uri.removeprefix("gs://").partition("/")
    return bucket, prefix.rstrip("/")


def download_dir(uri: str, dest: Path) -> int:
    from google.cloud import storage

    bucket, prefix = _split(uri)
    n = 0
    for blob in storage.Client().list_blobs(bucket, prefix=prefix + "/"):
        rel = blob.name[len(prefix) + 1:]
        if rel and not rel.endswith("/"):
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(dest / rel))
            n += 1
    if n == 0:
        raise FileNotFoundError(f"nothing under {uri}")
    return n


def upload_dir(src: Path, uri: str) -> int:
    from google.cloud import storage

    bucket, prefix = _split(uri)
    b = storage.Client().bucket(bucket)
    n = 0
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        b.blob(f"{prefix}/{f.relative_to(src)}").upload_from_filename(str(f))
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="gs://bucket/prefix of the PEFT adapter folder")
    ap.add_argument("--out", required=True, help="gs://bucket/prefix to write <name>-<variant>/ folders under")
    ap.add_argument("--name", default="h10")
    ap.add_argument("--variants", nargs="+", default=["int8", "int8_float16", "float16"])
    ap.add_argument("--base-model", default="openai/whisper-small")
    ap.add_argument("--work", default="/tmp/export")
    a = ap.parse_args()
    work = Path(a.work)
    adapter, merged = work / "adapter", work / "merged-hf"
    print(f"downloaded {download_dir(a.adapter, adapter)} adapter files", flush=True)
    merge_adapter(str(adapter), a.base_model, str(merged))
    for q in a.variants:
        out = work / f"{a.name}-{q}"
        subprocess.run(build_convert_cmd(str(merged), str(out), q), check=True)
        print(f"uploaded {upload_dir(out, f'{a.out.rstrip(chr(47))}/{a.name}-{q}')} files for {q}", flush=True)


if __name__ == "__main__":
    main()
