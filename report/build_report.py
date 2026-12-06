"""Build REPORT.md, charts and the README Findings block from results/*.json ONLY.

    python -m report.build_report                      # reads results/, writes REPORT.md, report/charts/*.png, README block
    python -m report.build_report --results path --out REPORT.md --no-readme

Every number comes from a result file; a section with no data prints "pending first run". Files flagged
`"synthetic": true` (offline smoke runs) are ignored. Nothing here estimates, interpolates or invents values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.results import load_results  # noqa: E402

PENDING = "pending first run"
START, END = "<!-- FINDINGS:START -->", "<!-- FINDINGS:END -->"
CONDITION_ORDER = ["clean16k", "tel_mulaw", "tel_loss2", "tel_loss5", "tel_loss10", "tel_snr20", "tel_snr10"]


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _bench(results: list[dict], split: str) -> list[dict]:
    return [r for r in results if r.get("kind") == "bench" and r.get("split") == split]


def _sorted_conditions(conds) -> list[str]:
    return sorted(set(conds), key=lambda c: CONDITION_ORDER.index(c) if c in CONDITION_ORDER else 99)


def _save(fig, charts_dir: Path, name: str) -> str:
    charts_dir.mkdir(parents=True, exist_ok=True)
    path = charts_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


# ---- R1 ------------------------------------------------------------------------------------------------------
def r1_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## R1. How do today's models do on Hinglish?", ""]
    findings: list[str] = []
    split_used = None
    for split in ("heldout", "test"):
        rows = _bench(results, split)
        if rows:
            split_used = split
            break
    if not split_used:
        return lines + [PENDING, ""], [f"R1 (model comparison): {PENDING}"]
    rows = _bench(results, split_used)
    runners = sorted({r["runner"] for r in rows})
    conds = _sorted_conditions(r["condition"] for r in rows)
    idx = {(r["runner"], r["condition"]): r for r in rows}
    first = rows[0]
    lines += [f"Split: `{split_used}`. Rates in percent. MER is script-insensitive, WER is raw (see docs/metrics.md).",
              f"Data: `{first.get('dataset')}`, {first.get('n_utterances')} utterances, {first.get('audio_seconds', 0) / 60:.1f} audio minutes.",
              "Latency columns were measured under heavy contention on one slow uplink and CPU (see docs/metrics.md): read them as "
              "diagnostics only. Runs that are missing a condition were skipped for time, see the note in the README.", "",
              "| Model | Condition | WER | CER | MER | Switch-point | Entity/number | p95 latency (ms) |",
              "|---|---|---|---|---|---|---|---|"]
    for rn in runners:
        for c in conds:
            r = idx.get((rn, c))
            if not r:
                continue
            m = r["metrics"]
            lines.append(f"| {rn} | {c} | {_pct(m['wer'])} | {_pct(m['cer'])} | {_pct(m['mer'])} | "
                         f"{_pct(m['switch_point_error'])} | {_pct(m['entity_error']['rate'])} | {r['latency_ms']['p95']:.0f} |")
    lines.append("")
    # chart 1: MER by condition
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / max(1, len(runners))
    for i, rn in enumerate(runners):
        ys = [100 * idx[(rn, c)]["metrics"]["mer"] if (rn, c) in idx else 0 for c in conds]
        ax.bar([j + i * w for j in range(len(conds))], ys, w, label=rn)
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(conds))], conds, rotation=30, ha="right")
    ax.set_ylabel("MER (%)")
    ax.set_title(f"R1: MER by condition ({split_used})")
    ax.legend(fontsize=8)
    lines += [f"![MER by condition]({rel}/{_save(fig, charts_dir, 'r1_mer_by_condition.png')})", ""]
    # chart 2: switch-point vs overall (clean condition if present)
    base_c = conds[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = list(range(len(runners)))
    ov = [100 * idx[(rn, base_c)]["metrics"]["mer"] if (rn, base_c) in idx else 0 for rn in runners]
    sp = [100 * idx[(rn, base_c)]["metrics"]["switch_point_error"] if (rn, base_c) in idx else 0 for rn in runners]
    ax.bar([x - 0.2 for x in xs], ov, 0.4, label="overall MER")
    ax.bar([x + 0.2 for x in xs], sp, 0.4, label="switch-point error")
    ax.set_xticks(xs, runners, rotation=20, ha="right")
    ax.set_ylabel("error (%)")
    ax.set_title(f"R1: errors near language switches ({base_c})")
    ax.legend()
    lines += [f"![Switch-point error]({rel}/{_save(fig, charts_dir, 'r1_switch_point.png')})", ""]
    # error taxonomy from per-language rates
    lines += ["### Error taxonomy (by reference word language, canonical tokens)", "",
              "| Model | Condition | Hindi words | English words | Numbers |", "|---|---|---|---|---|"]
    for rn in runners:
        r = idx.get((rn, base_c))
        if r:
            pl = r["metrics"].get("per_language_error", {})
            cells = [_pct(pl[k]["rate"]) if k in pl else "n/a" for k in ("hi", "en", "num")]
            lines.append(f"| {rn} | {base_c} | {' | '.join(cells)} |")
    lines.append("")
    best = min(runners, key=lambda rn: idx[(rn, base_c)]["metrics"]["mer"] if (rn, base_c) in idx else 9)
    if (best, base_c) in idx:
        findings.append(f"R1: lowest {base_c} MER on `{split_used}` is {best} at {_pct(idx[(best, base_c)]['metrics']['mer'])}% "
                        f"(switch-point error {_pct(idx[(best, base_c)]['metrics']['switch_point_error'])}%).")
    return lines, findings


# ---- R2 ------------------------------------------------------------------------------------------------------
def r2_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## R2. Does a LoRA fine-tune close the gap, and how much data is enough?", ""]
    sweeps = [r for r in results if r.get("kind") == "sweep"]
    if not sweeps:
        return lines + [PENDING, ""], [f"R2 (LoRA data-size curve): {PENDING}"]
    s = sweeps[-1]
    pts = sorted(s["points"], key=lambda p: p["hours"])
    lines += [f"Dev split, Whisper-small LoRA. Source: `{Path(s['_path']).name}`.", "",
              "| Training hours | WER | MER | Switch-point |", "|---|---|---|---|"]
    base = s.get("baseline")
    if base:
        lines.append(f"| 0 (zero-shot) | {_pct(base['wer'])} | {_pct(base['mer'])} | {_pct(base.get('switch_point_error'))} |")
    lines += [f"| {p['hours']:.1f} | {_pct(p['wer'])} | {_pct(p['mer'])} | {_pct(p.get('switch_point_error'))} |" for p in pts]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p["hours"] for p in pts], [100 * p["wer"] for p in pts], "o-", label="WER")
    ax.plot([p["hours"] for p in pts], [100 * p["mer"] for p in pts], "s-", label="MER")
    if base:
        ax.axhline(100 * base["mer"], color="grey", ls=":", label="zero-shot MER")
    ax.set_xscale("log")
    ax.set_xlabel("training hours")
    ax.set_ylabel("error (%)")
    ax.set_title("R2: error vs training data")
    ax.legend()
    lines += ["", f"![R2 curve]({rel}/{_save(fig, charts_dir, 'r2_wer_vs_hours.png')})", ""]
    return lines, [f"R2: dev MER goes from {_pct(pts[0]['mer'])}% at {pts[0]['hours']:.1f} h to {_pct(pts[-1]['mer'])}% at {pts[-1]['hours']:.1f} h."]


# ---- R3 ------------------------------------------------------------------------------------------------------
def r3_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## R3. What does int8 cost in accuracy versus latency and memory?", ""]
    rs = [r for r in results if r.get("kind") == "r3"]
    if not rs:
        return lines + [PENDING, ""], [f"R3 (int8 accuracy vs latency): {PENDING}"]
    pts = rs[-1]["points"]
    lines += ["| Quantization | WER | p50 latency (ms) | p95 latency (ms) | Memory (MB) |", "|---|---|---|---|---|"]
    lines += [f"| {p['quantization']} | {_pct(p['wer'])} | {p['latency_p50_ms']:.0f} | {p['latency_p95_ms']:.0f} | "
              f"{p['memory_mb']:.0f} |" for p in pts]
    fig, ax = plt.subplots(figsize=(6, 4))
    for p in pts:
        ax.scatter(p["latency_p95_ms"], 100 * p["wer"], s=40 + p["memory_mb"] / 20)
        ax.annotate(p["quantization"], (p["latency_p95_ms"], 100 * p["wer"]), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("p95 latency (ms)")
    ax.set_ylabel("WER (%)")
    ax.set_title("R3: accuracy vs latency (bubble = memory)")
    lines += ["", f"![R3]({rel}/{_save(fig, charts_dir, 'r3_accuracy_latency.png')})", ""]
    return lines, ["R3: see accuracy-latency table in REPORT.md."]


# ---- P1 ------------------------------------------------------------------------------------------------------
def p1_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## P1. Serving throughput, p95 and cost per audio hour", ""]
    lts = [r for r in results if r.get("kind") == "loadtest"]
    if not lts:
        return lines + [PENDING, ""], [f"P1 (serving load test): {PENDING}"]
    lines += ["| Platform | Best concurrency within p95 budget | Max x real time | Cost per audio hour (USD) | Prices verified |",
              "|---|---|---|---|---|"]
    findings = []
    for r in lts:
        s = r["summary"]
        cost = s["cost_per_audio_hour_usd"]
        lines.append(f"| {r['platform']} | {s['best_concurrency_within_budget']} | "
                     f"{s['max_audio_x_realtime_within_budget'] if s['max_audio_x_realtime_within_budget'] is None else round(s['max_audio_x_realtime_within_budget'], 1)} | "
                     f"{'n/a' if cost is None else f'{cost:.3f}'} | {r.get('prices_verified')} |")
        if cost is not None:
            findings.append(f"P1: {r['platform']} costs ${cost:.3f} per audio hour at concurrency {s['best_concurrency_within_budget']} "
                            f"(prices verified: {r.get('prices_verified')}).")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for r in lts:
        pts = sorted(r["points"], key=lambda p: p["concurrency"])
        axes[0].plot([p["concurrency"] for p in pts], [p["p95_ms"] for p in pts], "o-", label=f"{r['platform']} p95")
        axes[1].plot([p["concurrency"] for p in pts], [p["audio_x_realtime"] for p in pts], "o-", label=r["platform"])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("concurrent streams")
    axes[0].set_ylabel("p95 latency (ms)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("concurrent streams")
    axes[1].set_ylabel("audio seconds per wall second")
    axes[0].legend()
    axes[1].legend()
    lines += ["", f"![P1]({rel}/{_save(fig, charts_dir, 'p1_loadtest.png')})", ""]
    return lines, findings


# ---- P2 ------------------------------------------------------------------------------------------------------
def p2_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## P2. Canary: a bad model is caught and rolled back", ""]
    cs = [r for r in results if r.get("kind") == "canary"]
    if not cs:
        return lines + [PENDING, ""], [f"P2 (canary rollback): {PENDING}"]
    c = cs[-1]
    tl = c["timeline"]
    lines += [f"Outcome: **{c['outcome']}**.", "", "| Window | Canary weight (%) | Error ratio | p95 (ms) | Decision |", "|---|---|---|---|---|"]
    lines += [f"| {i} | {t['weight']} | {t['error_ratio']:.3f} | {t['p95_ms']:.0f} | {t['action']} |" for i, t in enumerate(tl)]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.step(range(len(tl)), [t["weight"] for t in tl], where="post", label="canary weight %")
    ax.plot(range(len(tl)), [100 * t["error_ratio"] for t in tl], "r.-", label="error ratio %")
    ax.set_xlabel("observation window")
    ax.set_title("P2: rollout timeline")
    ax.legend()
    lines += ["", f"![P2]({rel}/{_save(fig, charts_dir, 'p2_canary_timeline.png')})", ""]
    return lines, [f"P2: canary run outcome `{c['outcome']}` after {len(tl)} windows."]


def build(results_dir: str | Path = "results", out: str | Path = "REPORT.md", charts_dir: str | Path = "report/charts",
          readme: str | Path | None = "README.md") -> str:
    results = load_results(results_dir)
    out, charts_dir = Path(out), Path(charts_dir)
    try:
        rel = str(charts_dir.resolve().relative_to(out.resolve().parent))
    except ValueError:
        rel = str(charts_dir)
    header = ["# BoloBench report", "",
              "Generated by `python -m report.build_report` from `results/*.json` only. Sections without data say "
              f"\"{PENDING}\". Offline synthetic smoke runs are excluded. Cost figures use the prices in `config.yaml`; "
              "check `prices_verified` before quoting them.", "",
              f"Result files read: {len(results)}.", ""]
    body, findings = [], []
    for fn in (r1_section, r2_section, r3_section, p1_section, p2_section):
        b, f = fn(results, charts_dir, rel)
        body += b
        findings += f
    summary = ["## Summary", "", *[f"- {f}" for f in findings], ""]
    text = "\n".join(header + summary + body) + "\n"
    out.write_text(text, encoding="utf-8")
    if readme and Path(readme).exists():
        update_readme(Path(readme), findings)
    return text


def update_readme(path: Path, findings: list[str]) -> None:
    txt = path.read_text(encoding="utf-8")
    if START not in txt or END not in txt:
        return
    block = "\n".join(f"- {f}" for f in findings) if findings else f"- {PENDING}"
    head, rest = txt.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="REPORT.md")
    ap.add_argument("--charts", default="report/charts")
    ap.add_argument("--no-readme", action="store_true")
    a = ap.parse_args()
    build(a.results, a.out, a.charts, None if a.no_readme else "README.md")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
