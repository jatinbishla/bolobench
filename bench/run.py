"""Benchmark driver.

    python -m bench.run --manifest data/manifests/manifest.jsonl --split test --runners chirp whisper_small --out results/v1.0
    python -m bench.run --sample --runners mock             # offline: synthetic sample, results/_offline

Prints an estimated cost for paid runners first and refuses above the cost-guard limit unless --approve.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from bench import metrics
from bench.results import new_bench_result, write_result
from bench.runners.impl import build_runner
from common import costguard
from common.config import get, load_config
from data import degrade
from data.manifest import build_manifest, read_jsonl, select

AudioResolver = Callable[[dict, str], str]


def make_resolver(degraded_dir: str | Path, seed: int = 0) -> AudioResolver:
    """clean16k -> the record's own audio; tel_* -> degraded copy (created on demand with ffmpeg)."""

    def resolve(record: dict, condition: str) -> str:
        if condition == "clean16k":
            return record["audio"]
        out = Path(degraded_dir) / condition / f"{Path(record['audio']).stem}.wav"
        if not out.exists():
            degrade.degrade_file(record["audio"], degraded_dir, condition, seed)
        return str(out)

    return resolve


def estimate_cost(runners: list, records: list[dict], conditions: list[str]) -> costguard.CostEstimate:
    secs = sum(float(r.get("duration_s", 0.0)) for r in records) * len(conditions)
    lines, total = [], 0.0
    for rn in runners:
        c = rn.cost_usd(secs)
        total += c
        if rn.paid:
            lines.append(f"{rn.name} ({rn.model_id}): {secs / 60:.1f} audio min -> ${c:,.2f}")
    return costguard.CostEstimate(f"benchmark of {len(records)} utterances x {len(conditions)} conditions", total, lines)


def run_condition(runner, records: list[dict], condition: str, resolve: AudioResolver, split: str, dataset: str) -> dict:
    refs, hyps, lat, ents = [], [], [], []
    for rec in records:
        path = resolve(rec, condition)
        t0 = time.perf_counter()
        hyp = runner.transcribe(path, rec)
        lat.append((time.perf_counter() - t0) * 1000.0)
        refs.append(rec["text"])
        hyps.append(hyp)
        ents.append(rec.get("entities") or [])
    secs = sum(float(r.get("duration_s", 0.0)) for r in records)
    synthetic = all(r.get("source") == "synthetic" or r.get("mock_hyp") is not None for r in records)
    m = metrics.compute_all(refs, hyps, ents)
    return new_bench_result(runner=runner.name, model_id=runner.model_id, condition=condition, split=split,
                            dataset=dataset, metrics=m, latencies_ms=lat, audio_seconds=secs,
                            cost_usd=runner.cost_usd(secs), synthetic=synthetic)


def run_all(runners: list, records: list[dict], conditions: list[str], resolve: AudioResolver, split: str,
            dataset: str, out_dir: str | Path) -> list[Path]:
    paths = []
    for rn in runners:
        for cond in conditions:
            res = run_condition(rn, records, cond, resolve, split, dataset)
            p = write_result(Path(out_dir) / f"{rn.name}__{cond}__{split}.json", res)
            m = res["metrics"]
            print(f"{rn.name:14s} {cond:11s} WER {m['wer']:.3f}  MER {m['mer']:.3f}  switch {m['switch_point_error']:.3f}  -> {p}")
            paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--manifest", default="data/manifests/manifest.jsonl")
    ap.add_argument("--sample", action="store_true", help="use the synthetic sample (offline, results flagged synthetic)")
    ap.add_argument("--split", default=None)
    ap.add_argument("--runners", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--degraded-dir", default="data/degraded")
    ap.add_argument("--limit", type=int, default=None)
    costguard.add_args(ap)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    split = a.split or get(cfg, "bench.split")
    names = a.runners or get(cfg, "bench.runners")
    conditions = a.conditions or get(cfg, "bench.conditions")
    tmp = None
    if a.sample:
        from data.synth import make_sample

        tmp = tempfile.TemporaryDirectory()
        recs = build_manifest(read_jsonl(make_sample(tmp.name)))
        dataset, out = "synthetic-sample", a.out or str(Path(get(cfg, "paths.results_dir")) / "_offline")
        degraded = str(Path(tmp.name) / "degraded")
        split = split if split in ("train", "dev", "test", "heldout") else "test"
    else:
        recs = read_jsonl(a.manifest)
        dataset, out, degraded = Path(a.manifest).stem, a.out or str(Path(get(cfg, "paths.results_dir")) / "latest"), a.degraded_dir
    records = select(recs, split)
    if a.limit:
        records = records[: a.limit]
    if not records:
        raise SystemExit(f"no records in split '{split}'")
    runners = [build_runner(n, cfg) for n in names]
    costguard.enforce(estimate_cost(runners, records, conditions), a.approve, get(cfg, "cost.max_usd_without_approve"))
    run_all(runners, records, conditions, make_resolver(degraded), split, dataset, out)
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
