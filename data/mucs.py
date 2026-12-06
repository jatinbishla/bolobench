"""MUCS 2021 Hindi-English (OpenSLR SLR104, CC BY-SA 4.0): cut the test split into utterances and pick a seeded subset.

    python -m data.mucs --raw data/raw/mucs2021_hi_en/test/test --n 500 --seed 20261206

Outputs (audio and transcripts stay git-ignored; only the id list is committed):
  data/processed/mucs_test/16k/<utt_id>.wav        16 kHz mono utterance audio
  data/manifests/mucs_r1.jsonl                     full records (ignored by git: contains transcripts)
  data/manifests/mucs_r1_ids.json                  seed, filters and chosen ids (committed)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.audio import duration_s, run_ffmpeg
from data.manifest import write_jsonl

MIN_S, MAX_S, MIN_WORDS = 2.0, 25.0, 3


def read_kaldi(raw: Path) -> list[dict]:
    t = raw / "transcripts"
    text = dict(line.rstrip("\n").split(" ", 1) for line in (t / "text").read_text(encoding="utf-8").splitlines() if " " in line)
    spk = dict(line.split() for line in (t / "utt2spk").read_text().splitlines())
    recs = []
    for line in (t / "segments").read_text().splitlines():
        utt, rec, a, b = line.split()
        if utt in text:
            recs.append({"id": utt, "recording": rec, "speaker": spk[utt], "start": float(a), "end": float(b), "text": text[utt]})
    return recs


def eligible(r: dict) -> bool:
    return MIN_S <= r["end"] - r["start"] <= MAX_S and len(r["text"].split()) >= MIN_WORDS


def choose(recs: list[dict], n: int, seed: int) -> list[dict]:
    pool = sorted((r for r in recs if eligible(r)), key=lambda r: r["id"])
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda r: r["id"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/mucs2021_hi_en/test/test")
    ap.add_argument("--out", default="data/processed/mucs_test/16k")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--manifest", default="data/manifests/mucs_r1.jsonl")
    ap.add_argument("--ids", default="data/manifests/mucs_r1_ids.json")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    allrecs = read_kaldi(raw)
    chosen = choose(allrecs, a.n, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for r in chosen:
        dst = out / f"{r['id']}.wav"
        if not dst.exists():
            run_ffmpeg(["-ss", str(r["start"]), "-t", str(r["end"] - r["start"]), "-i", str(raw / f"{r['recording']}.wav"),
                        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])
        records.append({"id": r["id"], "speaker": r["speaker"], "audio": str(dst), "text": r["text"],
                        "duration_s": round(duration_s(dst), 3), "source": "mucs2021_hi_en", "split": "test"})
    write_jsonl(a.manifest, records)
    total = sum(x["duration_s"] for x in records)
    meta = {"dataset": "mucs2021_hi_en (OpenSLR SLR104, CC BY-SA 4.0, test split)", "seed": a.seed, "n_pool": sum(eligible(r) for r in allrecs),
            "n_total_test_segments": len(allrecs), "filters": {"min_s": MIN_S, "max_s": MAX_S, "min_words": MIN_WORDS},
            "selection": "sorted eligible ids, random.Random(seed).sample(pool, n), then sorted",
            "n": len(records), "audio_seconds": round(total, 1), "ids": [r["id"] for r in records]}
    Path(a.ids).write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(records)} utterances, {total / 60:.1f} min, {len({r['speaker'] for r in records})} speakers -> {a.manifest}")


if __name__ == "__main__":
    main()
