"""HO driver: the held-out Hinglish set recorded by the author (one speaker), same runners, decoding and metrics as R1.

    python -m bench.ho transcribe --runner chirp_3 --workers 4
    python -m bench.ho transcribe --runner whisper_small
    python -m bench.ho transcribe --runner h10 --model-dir data/models/h10-int8
    python -m bench.ho score --runners <names>

The audio, the manifest and the hypotheses are git-ignored (data/heldout, data/ho_cache): they are one person's voice and
transcripts. Result files under results/heldout hold metrics only. This reuses bench.r1 (cache, retries, scoring) and only
changes the cache directory, the manifest, the experiment tag and the dataset name.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bench import r1
from bench.run import estimate_cost, make_resolver
from bench.runners.impl import WhisperLocalRunner
from common import costguard
from common.config import get, load_config
from data.manifest import read_jsonl

EXPERIMENT = "HO"
DATASET = "heldout_hinglish_author_v1"
SPLIT = "author_heldout"  # not "heldout": the R1 section prefers that split name
CACHE = Path("data/ho_cache")
MANIFEST = "data/heldout/heldout.jsonl"
DEGRADED = "data/degraded/heldout"
H10_NAME = "whisper-small-lora-h10-ct2"
H10_NOTE = ("h10 here is the merged LoRA adapter exported to CTranslate2 int8 and run with faster-whisper on CPU "
            "(greedy, loops collapsed); the R2-test files for h10 are the HF fp16 adapter, so small differences are expected")


def build(name: str, cfg: dict, model_dir: str | None = None):
    if name == "h10":
        if not model_dir:
            raise SystemExit("--model-dir is required for h10")
        r = WhisperLocalRunner(size=str(model_dir), beam_size=1, temperature=0.0)
        r.name, r.model_id = H10_NAME, "faster-whisper/whisper-small-lora-h10/ct2-int8/greedy"
        return r
    return r1.build(name, cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["transcribe", "score"])
    ap.add_argument("--runner", default=None)
    ap.add_argument("--runners", nargs="*", default=None, help="default: chirp variants and gemini from config, whisper_small, h10")
    ap.add_argument("--conditions", nargs="*", default=r1.CONDITIONS)
    ap.add_argument("--model-dir", default="data/models/h10-int8")
    ap.add_argument("--out", default="results/heldout")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--config", default=None)
    costguard.add_args(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)
    r1.CACHE = CACHE
    records = read_jsonl(MANIFEST)
    if a.cmd == "score":
        runners = a.runners or [*get(cfg, "models.chirp_variants"), "gemini", "whisper_small", "h10"]
        r1.score(runners, records, a.conditions, Path(a.out), cfg, DATASET, experiment=EXPERIMENT, split=SPLIT,
                 build_fn=lambda n, c: build(n, c, a.model_dir), local_names={"h10": H10_NAME}, notes={"h10": H10_NOTE})
        return
    rn = build(a.runner, cfg, a.model_dir)
    costguard.enforce(estimate_cost([rn], records, a.conditions), a.approve, get(cfg, "cost.max_usd_without_approve"))
    resolve = make_resolver(DEGRADED)
    for cond in a.conditions:
        r1.transcribe(rn, records, cond, resolve, 1 if isinstance(rn, WhisperLocalRunner) else a.workers)


if __name__ == "__main__":
    main()
