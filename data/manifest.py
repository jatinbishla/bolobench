"""Manifest builder: train / dev / test / held-out splits with NO speaker leakage.

A manifest is JSONL, one record per utterance:
  {id, speaker, audio, text, duration_s, source, entities?, split}
Records whose `source` is in HELDOUT_SOURCES (the author's recordings) are always split="heldout" and never used for
training. Every other record is assigned a split by SPEAKER, so a speaker appears in exactly one split.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

HELDOUT_SOURCES = {"heldout"}
SPLITS = ("train", "dev", "test")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def assign_speakers(speakers: list[str], ratios: tuple[float, float, float], seed: int) -> dict[str, str]:
    """Shuffle speakers deterministically and cut by ratio (train, dev, test). Each split gets >= 1 speaker if possible."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    spk = sorted(set(speakers))
    random.Random(seed).shuffle(spk)
    n = len(spk)
    n_dev = max(1, round(ratios[1] * n)) if n >= 3 else 0
    n_test = max(1, round(ratios[2] * n)) if n >= 3 else 0
    n_train = n - n_dev - n_test
    if n >= 3 and n_train < 1:
        n_train, n_dev, n_test = n - 2, 1, 1
    out: dict[str, str] = {}
    for i, s in enumerate(spk):
        out[s] = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    return out


def build_manifest(records: list[dict], ratios: tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 0) -> list[dict]:
    regular = [r for r in records if r.get("source") not in HELDOUT_SOURCES]
    mapping = assign_speakers([r["speaker"] for r in regular], ratios, seed)
    out = []
    for r in records:
        r = dict(r)
        r["split"] = "heldout" if r.get("source") in HELDOUT_SOURCES else mapping[r["speaker"]]
        out.append(r)
    check_no_leakage(out)
    return out


def check_no_leakage(manifest: list[dict]) -> None:
    """Raise if any speaker appears in more than one split, or a held-out speaker appears in a training split."""
    by_speaker: dict[str, set[str]] = defaultdict(set)
    for r in manifest:
        by_speaker[(r.get("source") if r.get("source") in HELDOUT_SOURCES else "pub") + ":" + r["speaker"]].add(r["split"])
    bad = {s: sp for s, sp in by_speaker.items() if len(sp) > 1}
    if bad:
        raise ValueError(f"speaker leakage across splits: {bad}")
    pub_speakers = {r["speaker"] for r in manifest if r["split"] in SPLITS}
    held_speakers = {r["speaker"] for r in manifest if r["split"] == "heldout"}
    both = pub_speakers & held_speakers
    if both:
        raise ValueError(f"held-out speaker id also in a public split: {sorted(both)}")


def select(manifest: list[dict], split: str) -> list[dict]:
    return [r for r in manifest if r["split"] == split]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="JSONL files of unsplit records")
    ap.add_argument("--out", default="data/manifests/manifest.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    recs = [r for p in a.inputs for r in read_jsonl(p)]
    m = build_manifest(recs, seed=a.seed)
    write_jsonl(a.out, m)
    counts = {s: len(select(m, s)) for s in (*SPLITS, "heldout")}
    print(f"wrote {len(m)} records to {a.out}: {counts}")


if __name__ == "__main__":
    main()
