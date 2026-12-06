"""R4 verdict: the success criteria of docs/R4_PLAN.md section 6, evaluated from result files only.

    python -m bench.r4_verdict              # reads results/, writes results/r4/verdict.json

Thresholds are the ones fixed before the run. Held-out numbers (CT2 int8, both models) are like-for-like; the MUCS R1 test
and dev numbers are HF fp16 for R4 and for h10 (R2-test files and the dev comparison inside dev_r4.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.results import load_results, now_utc

HO_R4, HO_H10 = "whisper-small-lora-r4-ct2", "whisper-small-lora-h10-ct2"
TEST_R4, TEST_H10 = "whisper-small-lora-r4", "whisper-small-lora-h10"
LIMITS = {"heldout_clean16k": 20.0, "heldout_tel_mulaw": 25.0, "heldout_tel_snr10": 45.0, "mucs_r1_test_clean16k": 35.9,
          "mucs_dev_margin_vs_h10": 2.0}
PRECISION_NOTE = ("Held-out: R4 and h10 are both CTranslate2 int8 (faster-whisper, CPU), so that comparison is like-for-like. "
                  "MUCS R1 test: R4 is HF Transformers fp16, h10's R2-test numbers are HF fp16 too, so that comparison is "
                  "like-for-like as well, but held-out and MUCS numbers are not on the same precision.")


def _mer(rows: list[dict], experiment: str, runner: str, cond: str, split: str | None = None) -> float | None:
    for r in rows:
        if (r.get("kind") == "bench" and r.get("experiment") == experiment and r.get("runner") == runner
                and r.get("condition") == cond and (split is None or r.get("split") == split)):
            return round(100 * r["metrics"]["mer"], 2)
    return None


def _crit(cid: str, text: str, value: float | None, limit: float | None, ref: dict | None = None) -> dict:
    return {"id": cid, "criterion": text, "value": value, "limit": None if limit is None else round(limit, 2), "op": "<=",
            "pass": None if value is None or limit is None else value <= limit, **({"reference": ref} if ref else {})}


def compute(results: list[dict]) -> dict:
    h10_ho = {c: _mer(results, "HO", HO_H10, c) for c in ("clean16k", "tel_mulaw", "tel_snr10")}
    crits = [
        _crit("1", "held-out clean16k MER (percent)", _mer(results, "HO", HO_R4, "clean16k"), LIMITS["heldout_clean16k"],
              {"h10": h10_ho["clean16k"], "gemini": _mer(results, "HO", "gemini", "clean16k")}),
        _crit("2a", "held-out tel_mulaw MER (percent, in-family)", _mer(results, "HO", HO_R4, "tel_mulaw"),
              LIMITS["heldout_tel_mulaw"], {"h10": h10_ho["tel_mulaw"]}),
        _crit("2b", "held-out tel_snr10 MER (percent, in-family)", _mer(results, "HO", HO_R4, "tel_snr10"),
              LIMITS["heldout_tel_snr10"], {"h10": h10_ho["tel_snr10"]}),
        _crit("3a", "MUCS R1 test clean16k MER (percent)", _mer(results, "R4-test", TEST_R4, "clean16k"),
              LIMITS["mucs_r1_test_clean16k"], {"h10": _mer(results, "R2-test", TEST_H10, "clean16k")}),
    ]
    devs = [r for r in results if r.get("kind") == "r4_dev"]
    dev = devs[-1]["models"] if devs else {}
    r4_dev = {s: round(100 * v["mer"], 2) for s, v in dev.get(TEST_R4, {}).items()}
    h10_dev = {s: round(100 * v["mer"], 2) for s, v in dev.get(TEST_H10, {}).items()}
    crits.append(_crit("3b", "MUCS dev MER (percent), at most 2 points worse than h10 on the same dev ids", r4_dev.get("mucs"),
                       (h10_dev["mucs"] + LIMITS["mucs_dev_margin_vs_h10"]) if "mucs" in h10_dev else None,
                       {"h10": h10_dev.get("mucs")}))
    # criterion 4: only the sources with a zero-shot dev score can be compared (MUCS, from sweep.json)
    base = [r for r in results if r.get("kind") == "sweep" and r.get("baseline")]
    zero = {"mucs": round(100 * base[-1]["baseline"]["mer"], 2)} if base else {}
    worse = {s: {"r4": r4_dev[s], "zero_shot": z} for s, z in zero.items() if s in r4_dev and r4_dev[s] > z}
    r4_test = [r for r in results if r.get("kind") == "bench" and r.get("experiment") == "R4-test" and r.get("runner") == TEST_R4]
    ho_rows = [r for r in results if r.get("kind") == "bench" and r.get("experiment") == "HO" and r.get("runner") == HO_R4]
    health = {"r1_test": {r["condition"]: {"n_empty_hyp": r.get("n_empty_hyp"), "n_loop_collapsed": r.get("n_loop_collapsed")}
                          for r in r4_test},
              "heldout": {r["condition"]: {"n_empty_hyp": r.get("n_empty_hyp"), "n_loop_collapsed": r.get("n_loop_collapsed")}
                          for r in ho_rows},
              "dev": {s: {"n_empty_hyp": v.get("n_empty_hyp"), "n_loop_collapsed": v.get("n_loop_collapsed")}
                      for s, v in dev.get(TEST_R4, {}).items()}}
    empties = sum((v["n_empty_hyp"] or 0) for g in health.values() for v in g.values())
    crits.append({"id": "4", "criterion": "no source's dev MER worse than zero-shot Whisper-small (where a zero-shot dev score exists), "
                  "no empty outputs", "zero_shot_dev_mer_available_for": sorted(zero), "dev_mer_r4": r4_dev, "dev_mer_h10": h10_dev,
                  "worse_than_zero_shot": worse, "n_empty_hyp_total": empties,
                  "pass": None if not (zero and r4_dev) else (not worse and empties == 0),
                  "note": "zero-shot dev MER exists only for MUCS (R2 sweep baseline); the other three dev sources have no zero-shot "
                          "score, so the comparison is not possible for them. Loop-collapse counts are in `health`."})
    by = {c["id"]: c["pass"] for c in crits}
    c1, c2 = by["1"], (None if None in (by["2a"], by["2b"]) else by["2a"] and by["2b"])
    c3 = None if None in (by["3a"], by["3b"]) else by["3a"] and by["3b"]
    if None in (c1, c2, c3):
        verdict = "incomplete"
    elif c1 and c2 and c3:
        verdict = "success"
    elif not c1 and not c2:
        verdict = "failure"
    else:
        verdict = "partial"
    return {"kind": "r4_verdict", "experiment": "R4", "created_utc": now_utc(), "plan": "docs/R4_PLAN.md section 6",
            "criteria": crits,
            "groups": {"1_heldout_clean": c1, "2_heldout_telephony_both": c2, "3_mucs_preserved": c3, "4_sanity": by["4"]},
            "verdict": verdict,
            "definition": "success = 1, 2 and 3 met; partial = 1 or 2 met but 3 failed; failure = neither 1 nor 2 met. "
                          "(1 or 2 met while 3 passes but the other of 1/2 fails is not defined by the plan; reported as partial.)",
            "health": health, "precision_note": PRECISION_NOTE}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/r4/verdict.json")
    a = ap.parse_args()
    v = compute(load_results(a.results))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": v["verdict"], "groups": v["groups"]}))


if __name__ == "__main__":
    main()
