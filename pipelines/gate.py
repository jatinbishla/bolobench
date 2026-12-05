"""Release gate (pure logic + CLI).

Fails when, for any (condition, split) present in both candidate and baseline results:
  - candidate WER is worse than baseline by more than `max_wer_regression_pt` percentage points, or
and fails when candidate p95 latency exceeds the budget. No baseline -> WER check is skipped (reported, not silently
passed). Missing candidate results -> fail.

    python -m pipelines.gate --candidate results/candidate --baseline results/v1.0     # exit 1 on failure
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

from bench.results import load_results
from common.config import get, load_config


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps({"passed": self.passed, "reasons": self.reasons, "notes": self.notes}, indent=2)


def _key(r: dict) -> tuple[str, str]:
    return r["condition"], r["split"]


def evaluate(candidate: list[dict], baseline: list[dict] | None, max_wer_regression_pt: float,
             p95_budget_ms: float) -> GateResult:
    cand = [r for r in candidate if r.get("kind") == "bench"]
    if not cand:
        return GateResult(False, ["no candidate bench results"])
    reasons, notes = [], []
    base = {_key(r): r for r in (baseline or []) if r.get("kind") == "bench"}
    if not base:
        notes.append("no baseline results: WER regression check skipped")
    for r in cand:
        k = _key(r)
        p95 = r["latency_ms"]["p95"]
        if p95 > p95_budget_ms:
            reasons.append(f"{k}: p95 {p95:.0f} ms > budget {p95_budget_ms:.0f} ms")
        if k in base:
            delta_pt = round((r["metrics"]["wer"] - base[k]["metrics"]["wer"]) * 100.0, 9)
            if delta_pt > max_wer_regression_pt:
                reasons.append(f"{k}: WER regressed {delta_pt:.2f} pt > {max_wer_regression_pt} pt")
        elif base:
            notes.append(f"{k}: not in baseline, WER check skipped")
    return GateResult(not reasons, reasons, notes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--include-synthetic", action="store_true", help="offline smoke runs only")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    cand = load_results(a.candidate, include_synthetic=a.include_synthetic)
    base = load_results(a.baseline, include_synthetic=a.include_synthetic) if a.baseline else None
    res = evaluate(cand, base, get(cfg, "gates.max_wer_regression_pt"), get(cfg, "gates.p95_latency_budget_ms"))
    print(res.to_json())
    return 0 if res.passed else 1


if __name__ == "__main__":
    sys.exit(main())
