"""R1 driver: transcribe a manifest with real runners under several conditions, with retries and resume, then score.

    python -m bench.r1 transcribe --runner chirp_3 --conditions clean16k tel_mulaw --workers 8
    python -m bench.r1 score --runners <names from config bench.r1_runners> --out results/r1

Hypotheses are cached one JSON line per utterance in data/r1_cache/<runner>__<condition>.jsonl (git-ignored: it holds
transcripts). A re-run skips ids already present, so a crash or Ctrl-C loses nothing. `score` reads the caches only.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bench import metrics, textnorm
from bench.results import new_bench_result, write_result
from bench.run import estimate_cost, make_resolver
from bench.runners.impl import ChirpRunner, GeminiRunner, WhisperLocalRunner
from common import costguard
from common.cloud import GeminiClient, SttClient
from common.config import get, load_config
from data.manifest import read_jsonl

CONDITIONS = ["clean16k", "tel_mulaw", "tel_loss5", "tel_snr10"]
CACHE = Path("data/r1_cache")
def build(name: str, cfg: dict, cpu_threads: int = 0):
    variants = get(cfg, "models.chirp_variants")
    if name in variants:
        v = variants[name]
        r = ChirpRunner(SttClient(get(cfg, "gcp.project"), v["location"], name, v["language_codes"]),
                        get(cfg, "prices.chirp_usd_per_audio_minute"))
        r.name = name
        return r
    if name == "gemini":
        g = get(cfg, "models.gemini")
        r = GeminiRunner(GeminiClient(get(cfg, "gcp.project"), g["location"], g["model"], g.get("thinking_level")),
                         get(cfg, "prices.gemini_usd_per_audio_minute"))
        return r
    if name.startswith("whisper_"):
        r = WhisperLocalRunner(size=name.split("_", 1)[1], cpu_threads=cpu_threads, beam_size=1, temperature=0.0)  # greedy, no fallback: 2.5x faster on this Mac, same for every Whisper size
        r.name = name.replace("_", "-")
        return r
    raise KeyError(name)


def with_retries(fn, tries: int = 6, base: float = 2.0):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 (any SDK error: back off and retry, then give up loudly)
            if i == tries - 1:
                raise
            wait = base * 2 ** i + random.random()
            print(f"  retry {i + 1}/{tries - 1} after {type(e).__name__}: {str(e)[:120]} (sleep {wait:.0f}s)", flush=True)
            time.sleep(wait)


def cache_path(runner: str, cond: str) -> Path:
    return CACHE / f"{runner}__{cond}.jsonl"


def load_cache(runner: str, cond: str) -> dict[str, dict]:
    p = cache_path(runner, cond)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d
    return out


def transcribe(runner, records: list[dict], cond: str, resolve, workers: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    done = load_cache(runner.name, cond)
    todo = [r for r in records if r["id"] not in done]
    print(f"[{runner.name} {cond}] {len(done)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    lock = threading.Lock()
    n = 0

    def one(rec: dict) -> dict:
        path = resolve(rec, cond)
        t0 = time.perf_counter()
        hyp = with_retries(lambda: runner.transcribe(path, rec))
        for _ in range(2 if runner.paid else 0):  # an empty cloud reply is often transient (Gemini returns blanks): ask again
            if hyp.strip():
                break
            hyp = with_retries(lambda: runner.transcribe(path, rec))
        d = {"id": rec["id"], "hyp": hyp, "latency_ms": (time.perf_counter() - t0) * 1000.0}
        usage = getattr(getattr(runner, "client", None), "last_usage", None)
        if usage and not isinstance(runner, WhisperLocalRunner):
            d["usage"] = dict(usage)
        return d

    with open(cache_path(runner.name, cond), "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for fut in as_completed(futs):
            d = fut.result()
            with lock:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
                if n % 50 == 0:
                    print(f"  [{runner.name} {cond}] {n}/{len(todo)}", flush=True)


def score(names: list[str], records: list[dict], conditions: list[str], out: Path, cfg: dict, dataset: str, experiment: str = "R1",
          split: str = "test", build_fn=None, local_names: dict[str, str] | None = None, notes: dict[str, str] | None = None) -> None:
    """`local_names` maps a runner key to the label of a free local model (no cost, not built); `notes` adds a note to its files."""
    local_names = local_names or {}
    for name in names:
        is_local = name.startswith("whisper_") or name in local_names
        rn = (build_fn or build)(name, cfg) if not is_local else None
        label = local_names.get(name) or (name.replace("_", "-") if name.startswith("whisper_") else name)
        for cond in conditions:
            c = load_cache(label, cond)
            if len(c) < len(records):
                print(f"skip {label} {cond}: {len(c)}/{len(records)} cached")
                continue
            refs = [r["text"] for r in records]
            raw_hyps = [c[r["id"]]["hyp"] for r in records]
            hyps = [textnorm.collapse_repeats(h) for h in raw_hyps]
            lat = [c[r["id"]]["latency_ms"] for r in records]
            m = metrics.compute_all(refs, hyps, [r.get("entities") or [] for r in records])
            n_loops = sum(1 for a, b in zip(raw_hyps, hyps, strict=True) if a.split() != b.split())
            secs = sum(r["duration_s"] for r in records)
            extra = {"n_empty_hyp": sum(1 for h in hyps if not h.strip()), "n_loop_collapsed": n_loops}
            if n_loops:  # keep the uncollapsed numbers next to the reported ones
                mu = metrics.compute_all(refs, raw_hyps, [r.get("entities") or [] for r in records])
                extra["metrics_without_loop_collapse"] = {k: mu[k] for k in ("wer", "cer", "mer", "switch_point_error")}
            cost = rn.cost_usd(secs) if rn else 0.0
            if name == "gemini":
                u = [c[r["id"]].get("usage") for r in records]
                if all(u):
                    pin, pout = get(cfg, "prices.gemini_input_usd_per_1m_tokens"), get(cfg, "prices.gemini_output_usd_per_1m_tokens")
                    p = sum(x["prompt"] for x in u)
                    o = sum(x["output"] + x["thoughts"] for x in u)
                    cost = p / 1e6 * pin + o / 1e6 * pout
                    extra["tokens"] = {"prompt": p, "output": sum(x["output"] for x in u), "thoughts": sum(x["thoughts"] for x in u)}
            if name in get(cfg, "models.chirp_variants"):
                # billing rounds each request up to a whole second
                import math

                cost = sum(math.ceil(r["duration_s"]) for r in records) / 60.0 * get(cfg, "prices.chirp_usd_per_audio_minute")
                v = get(cfg, "models.chirp_variants")[name]
                extra["location"], extra["language_codes"] = v["location"], v["language_codes"]
            if notes and name in notes:
                extra["note"] = notes[name]
            model_id = rn.model_id if rn else (f"faster-whisper/{name.split('_', 1)[1]}/int8/greedy" if name.startswith("whisper_") else label)
            res = new_bench_result(runner=label, model_id=model_id, condition=cond, split=split, dataset=dataset, metrics=m,
                                   latencies_ms=lat, audio_seconds=secs, cost_usd=cost, synthetic=False,
                                   extra=extra | {"experiment": experiment})
            write_result(out / f"{label}__{cond}__{split}.json", res)
            print(f"{label:22s} {cond:10s} WER {m['wer']:.3f} CER {m['cer']:.3f} MER {m['mer']:.3f} switch {m['switch_point_error']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["transcribe", "score"])
    ap.add_argument("--runner", default=None)
    ap.add_argument("--runners", nargs="*", default=None, help="default: bench.r1_runners in config.yaml")
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--manifest", default="data/manifests/mucs_r1.jsonl")
    ap.add_argument("--degraded-dir", default="data/degraded/mucs_r1")
    ap.add_argument("--out", default="results/r1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu-threads", type=int, default=0, help="CTranslate2 threads for local Whisper (0 = library default)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default=None)
    costguard.add_args(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)
    records = read_jsonl(a.manifest)[: a.limit]
    if a.cmd == "score":
        score(a.runners or get(cfg, "bench.r1_runners"), records, a.conditions, Path(a.out), cfg, "mucs2021_hi_en_test_subset500")
        return
    rn = build(a.runner, cfg, a.cpu_threads)
    costguard.enforce(estimate_cost([rn], records, a.conditions), a.approve, get(cfg, "cost.max_usd_without_approve"))
    resolve = make_resolver(a.degraded_dir)
    for cond in a.conditions:
        transcribe(rn, records, cond, resolve, 1 if isinstance(rn, WhisperLocalRunner) else a.workers)


if __name__ == "__main__":
    main()
