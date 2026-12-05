"""Results JSON writer, reader and BigQuery loader.

Every number in README / REPORT.md must come from a file written here. Result files carry `synthetic: true` when they
were produced from the offline synthetic sample; the report ignores those.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def now_utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100); 0.0 for an empty list."""
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def new_bench_result(*, runner: str, model_id: str, condition: str, split: str, dataset: str, metrics: dict,
                     latencies_ms: list[float], audio_seconds: float, cost_usd: float, synthetic: bool,
                     extra: dict | None = None) -> dict[str, Any]:
    wall = sum(latencies_ms) / 1000.0
    res = {
        "schema_version": SCHEMA_VERSION,
        "kind": "bench",
        "runner": runner,
        "model_id": model_id,
        "condition": condition,
        "split": split,
        "dataset": dataset,
        "n_utterances": metrics.get("n_utterances", len(latencies_ms)),
        "audio_seconds": audio_seconds,
        "metrics": metrics,
        "latency_ms": {
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "mean": (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0,
        },
        "rtf": (wall / audio_seconds) if audio_seconds else 0.0,
        "cost_usd": cost_usd,
        "synthetic": synthetic,
        "created_utc": now_utc(),
    }
    if extra:
        res.update(extra)
    return res


def write_result(path: str | Path, result: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_results(results_dir: str | Path, include_synthetic: bool = False) -> list[dict[str, Any]]:
    out = []
    for p in sorted(Path(results_dir).rglob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(r, dict) or "kind" not in r:
            continue
        if r.get("synthetic") and not include_synthetic:
            continue
        r["_path"] = str(p)
        out.append(r)
    return out


def flatten_for_bq(result: dict[str, Any]) -> dict[str, Any]:
    """One BigQuery row per bench result (flat scalar columns + the full JSON for anything else)."""
    m = result.get("metrics", {})
    lat = result.get("latency_ms", {})
    return {
        "run_ts": result.get("created_utc"),
        "kind": result.get("kind"),
        "runner": result.get("runner"),
        "model_id": result.get("model_id"),
        "condition": result.get("condition"),
        "split": result.get("split"),
        "dataset": result.get("dataset"),
        "n_utterances": result.get("n_utterances"),
        "audio_seconds": result.get("audio_seconds"),
        "wer": m.get("wer"),
        "cer": m.get("cer"),
        "mer": m.get("mer"),
        "switch_point_error": m.get("switch_point_error"),
        "entity_error": (m.get("entity_error") or {}).get("rate"),
        "latency_p50_ms": lat.get("p50"),
        "latency_p95_ms": lat.get("p95"),
        "cost_usd": result.get("cost_usd"),
        "raw_json": json.dumps({k: v for k, v in result.items() if k != "_path"}, ensure_ascii=False),
    }


BQ_SCHEMA = [
    ("run_ts", "TIMESTAMP"), ("kind", "STRING"), ("runner", "STRING"), ("model_id", "STRING"),
    ("condition", "STRING"), ("split", "STRING"), ("dataset", "STRING"), ("n_utterances", "INTEGER"),
    ("audio_seconds", "FLOAT"), ("wer", "FLOAT"), ("cer", "FLOAT"), ("mer", "FLOAT"),
    ("switch_point_error", "FLOAT"), ("entity_error", "FLOAT"), ("latency_p50_ms", "FLOAT"),
    ("latency_p95_ms", "FLOAT"), ("cost_usd", "FLOAT"), ("raw_json", "STRING"),
]


def load_to_bigquery(results: list[dict[str, Any]], loader) -> int:
    """Insert bench results via `loader.insert_rows` (common.cloud.BigQueryLoader, mocked in tests).

    Synthetic results are never loaded. Raises if BigQuery reports row errors.
    """
    rows = [flatten_for_bq(r) for r in results if r.get("kind") == "bench" and not r.get("synthetic")]
    if not rows:
        return 0
    errors = loader.insert_rows(rows)
    if errors:
        raise RuntimeError(f"BigQuery insert errors: {errors}")
    return len(rows)
