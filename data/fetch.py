"""Licence-checked dataset fetchers. Code only: nothing downloads unless you pass --execute.

    python -m data.fetch mucs2021_hi_en            # prints the plan (URLs, approx size), downloads nothing
    python -m data.fetch mucs2021_hi_en --execute  # downloads (refuses > 2 GB without --yes-large)

Datasets whose licence is not cleared raise ExcludedError ("excluded: licence").
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from data.datasets import BY_ID, Dataset

LARGE_GB = 2.0


class ExcludedError(RuntimeError):
    pass


def plan(dataset_id: str) -> tuple[Dataset, list[str]]:
    if dataset_id not in BY_ID:
        raise KeyError(f"unknown dataset: {dataset_id}")
    d = BY_ID[dataset_id]
    if not d.usable:
        raise ExcludedError(f"{d.id}: excluded: licence ({d.licence})")
    steps: list[str] = []
    if d.fetch_kind == "openslr":
        steps += [f"GET {u}" for u in d.fetch_args["files"]]
    elif d.fetch_kind == "hf":
        a = d.fetch_args
        steps.append(f"huggingface_hub snapshot_download repo={a['repo_id']} config={a.get('config')}"
                     + (" (needs HF_TOKEN and accepted terms)" if a.get("needs_token") else ""))
    elif d.fetch_kind == "manual":
        steps.append(d.fetch_args["instructions"])
    return d, steps


def _download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    out = dest / url.rsplit("/", 1)[-1]
    urllib.request.urlretrieve(url, out)  # noqa: S310 (fixed https URLs from the registry)
    return out


def _download_hf(d: Dataset, dest: Path) -> None:
    import os

    from huggingface_hub import snapshot_download  # optional dependency, imported lazily

    a = d.fetch_args
    token = os.environ.get("HF_TOKEN") if a.get("needs_token") else None
    if a.get("needs_token") and not token:
        raise RuntimeError("HF_TOKEN not set; accept the dataset terms on Hugging Face and export HF_TOKEN")
    snapshot_download(repo_id=a["repo_id"], repo_type="dataset", local_dir=str(dest), token=token,
                      allow_patterns=[f"*{a['config']}*"] if a.get("config") else None)


def fetch(dataset_id: str, out_dir: str | Path = "data/raw", execute: bool = False, yes_large: bool = False) -> list[str]:
    d, steps = plan(dataset_id)
    print(f"[fetch] {d.id}: {d.licence}; approx {d.download_gb:.1f} GB")
    for s in steps:
        print(f"  - {s}")
    if not execute:
        print("[fetch] dry run: pass --execute to download")
        return steps
    if d.download_gb > LARGE_GB and not yes_large:
        raise RuntimeError(f"{d.id} is about {d.download_gb:.1f} GB; pass --yes-large to download")
    dest = Path(out_dir) / d.id
    dest.mkdir(parents=True, exist_ok=True)
    if d.fetch_kind == "openslr":
        for u in d.fetch_args["files"]:
            print(f"[fetch] downloading {u}")
            _download_url(u, dest)
    elif d.fetch_kind == "hf":
        _download_hf(d, dest)
    elif d.fetch_kind == "manual":
        print("[fetch] manual dataset: follow the step above")
    return steps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--yes-large", action="store_true")
    a = p.parse_args()
    try:
        fetch(a.dataset, a.out, a.execute, a.yes_large)
    except ExcludedError as e:
        print(f"REFUSED {e}", file=sys.stderr)
        raise SystemExit(2) from e


if __name__ == "__main__":
    main()
