"""Static leaderboard site generated from results/*.json only (no server, no JS, safe to host on GCS or GitHub Pages).

    python -m leaderboard.site --results results --out leaderboard/site
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

from bench.results import load_results

PENDING = "pending first run"
COLUMNS = [("clean16k", "Clean 16 kHz"), ("tel_mulaw", "Telephony (G.711)"), ("tel_loss5", "Telephony + 5% loss")]


def rows_from_results(results: list[dict], split: str = "test") -> list[dict]:
    by_model: dict[str, dict] = {}
    for r in results:
        if r.get("kind") != "bench" or r.get("split") != split:
            continue
        row = by_model.setdefault(r["runner"], {"runner": r["runner"], "model_id": r.get("model_id", ""), "cells": {}})
        row["cells"][r["condition"]] = r["metrics"]
    rows = list(by_model.values())
    rows.sort(key=lambda x: x["cells"].get("clean16k", {}).get("mer", float("inf")))
    return rows


def _pct(x: float | None) -> str:
    return PENDING if x is None else f"{100 * x:.1f}"


def render(rows: list[dict]) -> str:
    head = "".join(f"<th colspan='2'>{html.escape(label)}</th>" for _, label in COLUMNS)
    sub = "".join("<th>MER %</th><th>WER %</th>" for _ in COLUMNS)
    body = []
    for i, r in enumerate(rows, 1):
        cells = ""
        for cond, _ in COLUMNS:
            m = r["cells"].get(cond)
            cells += f"<td>{_pct(m['mer']) if m else '-'}</td><td>{_pct(m['wer']) if m else '-'}</td>"
        body.append(f"<tr><td>{i}</td><td>{html.escape(r['runner'])}<br><small>{html.escape(r['model_id'])}</small></td>{cells}</tr>")
    table = (f"<table><thead><tr><th>#</th><th>Model</th>{head}</tr><tr><th></th><th></th>{sub}</tr></thead>"
             f"<tbody>{''.join(body)}</tbody></table>") if rows else f"<p>{PENDING}: no committed results yet.</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BoloBench leaderboard</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:.4rem .6rem;text-align:right}}
td:nth-child(2),th:nth-child(2){{text-align:left}}th{{background:#f5f5f5}}</style></head>
<body><h1>BoloBench leaderboard</h1>
<p>Hinglish speech recognition. Lower is better. MER is script-insensitive; WER is raw. Generated from committed results files.</p>
{table}
</body></html>
"""


def build(results_dir: str | Path, out_dir: str | Path, split: str = "test") -> Path:
    rows = rows_from_results(load_results(results_dir), split)
    out = Path(out_dir) / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="leaderboard/site")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    print(build(a.results, a.out, a.split))


if __name__ == "__main__":
    main()
