"""R3: accuracy, latency and memory of ONE faster-whisper (CTranslate2) variant on the R1 test subset.

    python -m bench.r3 --model-dir /models/h10-int8 --compute-type int8 --device cuda \\
        --root gs://bolobench-bolobench-data/mucs --conditions clean16k tel_mulaw tel_snr10 --out results/r3

One process per variant, so peak memory is that variant's alone. `--root` is a local directory or gs:// prefix laid out
as in the data bucket: manifests/mucs_r1.jsonl, 16k/<id>.wav, degraded/<condition>/<id>.wav. Decoding mirrors R1 (greedy,
no temperature fallback, language hi, repetition loops collapsed before scoring), so the numbers are comparable with
results/r1 and results/r2. Utterances are decoded one at a time: latency is per-request latency at concurrency 1.
Writes <out>/r3__<label>__<condition>.json (label = --label or compute type + device). Nothing here is mocked: it needs
a GPU image for --device cuda.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import time
from pathlib import Path

from bench import metrics, textnorm
from bench.results import now_utc, percentile, write_result


def _gcs_get(root: str, rel: str, cache: Path) -> Path:
    dest = cache / rel
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if root.startswith("gs://"):
        from google.cloud import storage

        bucket, _, prefix = root.removeprefix("gs://").partition("/")
        storage.Client().bucket(bucket).blob(f"{prefix.rstrip('/')}/{rel}").download_to_filename(str(dest))
    else:
        return Path(root) / rel
    return dest


def gpu_mem_mb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=True,
                             capture_output=True, text=True).stdout.split()[0]
        return float(out)
    except Exception:  # noqa: BLE001
        return None


def dir_size_mb(path: str) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def audio_rel(cond: str, uid: str) -> str:
    return f"16k/{uid}.wav" if cond == "clean16k" else f"degraded/{cond}/{uid}.wav"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--compute-type", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--label", default=None)
    ap.add_argument("--root", required=True)
    ap.add_argument("--conditions", nargs="+", default=["clean16k", "tel_mulaw", "tel_loss5", "tel_snr10"])
    ap.add_argument("--limit", type=int, default=0, help="first N utterances only (0 = all 500)")
    ap.add_argument("--out", default="results/r3")
    ap.add_argument("--upload-to", default=None)
    a = ap.parse_args()
    label = a.label or f"{a.compute_type}_{a.device}"
    cache = Path("/tmp/r3_cache")
    manifest = _gcs_get(a.root, "manifests/mucs_r1.jsonl", cache)
    recs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.limit:
        recs = recs[: a.limit]
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(a.model_dir, device=a.device, compute_type=a.compute_type)
    load_s = time.perf_counter() - t0
    for cond in a.conditions:
        paths = [_gcs_get(a.root, audio_rel(cond, r["id"]), cache) for r in recs]
        list(model.transcribe(str(paths[0]), language="hi", beam_size=1, temperature=0.0)[0])  # warm-up, not timed
        raw, lat, audio_s = [], [], 0.0
        for p in paths:
            t = time.perf_counter()
            segs, info = model.transcribe(str(p), language="hi", task="transcribe", beam_size=1, temperature=0.0)
            raw.append(" ".join(s.text.strip() for s in segs))
            lat.append((time.perf_counter() - t) * 1000.0)
            audio_s += float(info.duration)
        hyps = [textnorm.collapse_repeats(h) for h in raw]
        m = metrics.compute_all([r["text"] for r in recs], hyps)
        res = {"schema_version": 1, "kind": "r3", "label": label, "compute_type": a.compute_type, "device": a.device,
               "condition": cond, "experiment": "R3", "split": "test", "dataset": "mucs2021_hi_en_test_subset500",
               "n_utterances": len(recs), "metrics": m, "cost_usd": 0.0, "audio_seconds": audio_s,
               "wer": m["wer"], "cer": m["cer"], "mer": m["mer"], "switch_point_error": m["switch_point_error"],
               "latency_ms_p50": percentile(lat, 50), "latency_ms_p95": percentile(lat, 95),
               "latency_ms_mean": sum(lat) / len(lat),
               "latency_ms": {"p50": percentile(lat, 50), "p95": percentile(lat, 95), "mean": sum(lat) / len(lat)}, "rtf": sum(lat) / 1000.0 / max(audio_s, 1e-9),
               "model_load_s": load_s, "model_dir_mb": dir_size_mb(a.model_dir), "gpu_mem_mb_after": gpu_mem_mb(),
               "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if _is_linux() else 1048576),
               "created_utc": now_utc(), "synthetic": False}
        out = write_result(Path(a.out) / f"r3__{label}__{cond}.json", res)
        print(out, f"wer={m['wer']:.4f} p50={res['latency_ms_p50']:.0f}ms rtf={res['rtf']:.3f}", flush=True)
        if a.upload_to:
            from loadtest.driver import upload_file

            upload_file(str(out), f"{a.upload_to.rstrip('/')}/{out.name}")


def _is_linux() -> bool:
    import sys

    return sys.platform.startswith("linux")


if __name__ == "__main__":
    main()
