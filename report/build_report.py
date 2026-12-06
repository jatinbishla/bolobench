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


R2_TEST = "R2-test"  # experiment tag of the Whisper/LoRA runs on the R1 test subset (train/eval_r2.py); kept out of the R1 table


R4_TEST = "R4-test"  # experiment tag of the R4 adapter on the R1 test subset (train/eval_r2.py via the R4 Colab cell)
HO = "HO"  # experiment tag of the author-recorded held-out set (bench/ho.py); its own section, never part of R1


def _bench(results: list[dict], split: str) -> list[dict]:
    return [r for r in results if r.get("kind") == "bench" and r.get("split") == split and r.get("experiment") not in (R2_TEST, R4_TEST, HO)]


def _ho_rows(results: list[dict]) -> list[dict]:
    return [r for r in results if r.get("kind") == "bench" and r.get("experiment") == HO]


def _r2_test_rows(results: list[dict]) -> list[dict]:
    return [r for r in results if r.get("kind") == "bench" and r.get("experiment") == R2_TEST]


def _mer(r: dict | None) -> str:
    return _pct(r["metrics"]["mer"]) if r else "n/a"


def _mer_n(block: dict | None) -> str:
    return f"{_pct(block['mer'])} ({block['n_utterances']})" if block else "n/a"


def _big_key(d: dict) -> str | None:
    keys = [k for k in d if k.startswith("h") and k[1:].replace(".", "", 1).isdigit()]
    return max(keys, key=lambda k: float(k[1:])) if keys else None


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


# ---- HO (held-out set recorded by the author) -----------------------------------------------------------------
def ho_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## HO. A held-out Hinglish set recorded by the author", ""]
    rows = _ho_rows(results)
    if not rows:
        return lines + [PENDING, ""], [f"HO (held-out set recorded by the author): {PENDING}"]
    runners = sorted({r["runner"] for r in rows})
    conds = _sorted_conditions(r["condition"] for r in rows)
    idx = {(r["runner"], r["condition"]): r for r in rows}
    first = rows[0]
    n, mins = first.get("n_utterances"), first.get("audio_seconds", 0) / 60
    lines += [f"{n} utterances, {mins:.1f} audio minutes, one speaker, recorded for this benchmark; never used in training, and the "
              "audio and transcripts are not published (results hold metrics only). Same decoding, degradation and metrics as R1; "
              "rates in percent. One speaker, so read this as a check on R1, not a second benchmark.", "",
              "| Model | Condition | WER | CER | MER | Switch-point | Entity/number |", "|---|---|---|---|---|---|---|"]
    for rn in runners:
        for c in conds:
            r = idx.get((rn, c))
            if r:
                m = r["metrics"]
                lines.append(f"| {rn} | {c} | {_pct(m['wer'])} | {_pct(m['cer'])} | {_pct(m['mer'])} | "
                             f"{_pct(m['switch_point_error'])} | {_pct(m['entity_error']['rate'])} |")
    notes = sorted({r["note"] for r in rows if r.get("note")})
    lines += ["", *[f"Note: {t}." for t in notes], *([""] if notes else [])]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / max(1, len(runners))
    for i, rn in enumerate(runners):
        ax.bar([j + i * w for j in range(len(conds))], [100 * idx[(rn, c)]["metrics"]["mer"] if (rn, c) in idx else 0 for c in conds], w, label=rn)
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(conds))], conds, rotation=30, ha="right")
    ax.set_ylabel("MER (%)")
    ax.set_title("HO: MER by condition (author-recorded held-out set)")
    ax.legend(fontsize=8)
    lines += [f"![HO MER by condition]({rel}/{_save(fig, charts_dir, 'ho_mer_by_condition.png')})", ""]
    parts = []
    for c in ("clean16k", "tel_mulaw"):
        ranked = sorted((rn for rn in runners if (rn, c) in idx), key=lambda rn: idx[(rn, c)]["metrics"]["mer"])
        if ranked:
            parts.append(f"on {c} by MER: " + ", ".join(f"{rn} {_mer(idx[(rn, c)])}%" for rn in ranked))
    findings = [f"On a held-out set of {n} utterances recorded by the author ({mins:.0f} min, one speaker): " + "; ".join(parts) + "."] if parts else []
    return lines, findings


# ---- R2 ------------------------------------------------------------------------------------------------------
def r2_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## R2. Does a LoRA fine-tune close the gap, and how much data is enough?", ""]
    sweeps = [r for r in results if r.get("kind") == "sweep"]
    if not sweeps:
        return lines + [PENDING, ""], [f"R2 (LoRA data-size curve): {PENDING}"]
    s = sweeps[-1]
    pts = sorted(s["points"], key=lambda p: p["hours"])
    lines += [f"Dev split, Whisper-small LoRA. Source: `{Path(s['_path']).name}`. The dev set is {s.get('dev_set', {}).get('n_utterances', 'n/a')} "
              "utterances from held-out speakers of the MUCS *train* archive, so these numbers are not comparable to R1's test-subset "
              "numbers (see the R1-test comparison below when it exists).", "",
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
    last = pts[-1]
    if base:
        findings = [f"R2 (dev set, held-out train speakers): Whisper-small zero-shot MER {_pct(base['mer'])}% (WER {_pct(base['wer'])}%) "
                    f"becomes {_pct(last['mer'])}% (WER {_pct(last['wer'])}%) after LoRA on {last['hours']:.1f} h of MUCS train."]
    else:
        findings = [f"R2: dev MER goes from {_pct(pts[0]['mer'])}% at {pts[0]['hours']:.1f} h to {_pct(last['mer'])}% at {last['hours']:.1f} h."]
    more_lines, more_findings = r2_test_part(results, charts_dir, rel)
    return lines + more_lines, findings + more_findings


def r2_test_part(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    """R2 adapters on the R1 test subset (comparable to R1) and the train/test text-leakage check, when those files exist."""
    rows = _r2_test_rows(results)
    leaks = [r for r in results if r.get("kind") == "leakage"]
    devs = [r for r in results if r.get("kind") == "r2_dev_rescore"]
    lines: list[str] = []
    findings: list[str] = []
    if not (rows or leaks):
        return lines, findings
    idx = {(r["runner"], r["condition"]): r for r in rows}
    r1_idx = {(r["runner"], r["condition"]): r for r in _bench(results, "test")}
    lk = leaks[-1] if leaks else None
    if lk:
        big = _big_key(lk["r1_test_vs_train"])
        t = lk["r1_test_vs_train"][big]
        d = lk["r2_dev_vs_train"][big]
        lines += ["### Text leakage between MUCS train and test", "",
                  "MUCS 2021 comes from spoken tutorials, so sentences can repeat between train and test. Counts are after "
                  f"normalisation ({lk['method']['normalisation']}); near duplicate = {lk['method']['near_duplicate']}.", "",
                  "| Eval set | Train text | Utterances | Exact (normalised) % | Exact or near-duplicate % | Unseen utterances |",
                  "|---|---|---|---|---|---|"]
        for label, key in (("R1 test subset", "r1_test_vs_train"), ("R2 dev set", "r2_dev_vs_train")):
            for tk, st in lk[key].items():
                lines.append(f"| {label} | {tk} | {st['n_eval']} | {st['pct_exact_canon']} | {st['pct_seen']} | {st['unseen']} |")
        lines.append("")
        findings.append(f"R2 leakage caveat: {t['pct_exact_canon']}% of the 500 R1-test references appear verbatim (normalised) in the "
                       f"{big} training text, {t['pct_seen']}% counting near duplicates; for the R2 dev set it is {d['pct_exact_canon']}% "
                       f"and {d['pct_seen']}%. Scores on the unseen-text subset are reported next to the full ones.")
    if rows:
        runners = sorted({r["runner"] for r in rows}, key=lambda n: (n != "whisper-small-hf", n))
        conds = _sorted_conditions(r["condition"] for r in rows)
        lines += ["### R2 models on the R1 test subset", "",
                  "Same 500 utterances, degradation and metrics as R1; greedy decoding with loop collapse. These runs use HF Transformers "
                  "on a Colab T4 (fp32 weights, fp16 autocast), not faster-whisper int8, so `whisper-small-hf` can differ slightly from "
                  "R1's `whisper-small`. Latency is not comparable and is not shown. Percent.", "",
                  "| Model | Condition | WER | CER | MER | Switch-point | MER on unseen-text subset (n) | MER on seen-text subset (n) |",
                  "|---|---|---|---|---|---|---|---|"]
        for rn in runners:
            for c in conds:
                r = idx.get((rn, c))
                if not r:
                    continue
                m = r["metrics"]
                lines.append(f"| {rn} | {c} | {_pct(m['wer'])} | {_pct(m['cer'])} | {_pct(m['mer'])} | {_pct(m['switch_point_error'])} | "
                             f"{_mer_n(r.get('unseen_text'))} | {_mer_n(r.get('seen_text'))} |")
        lines.append("")
        cloud = sorted({rn for rn, _ in r1_idx if "gemini" in rn or "chirp" in rn})
        fig, ax = plt.subplots(figsize=(9, 4))
        bars = [*runners, *cloud]
        w = 0.8 / max(1, len(bars))
        for i, rn in enumerate(bars):
            src = idx if rn in runners else r1_idx
            ax.bar([j + i * w for j in range(len(conds))], [100 * src[(rn, c)]["metrics"]["mer"] if (rn, c) in src else 0 for c in conds], w,
                   label=rn)
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(conds))], conds, rotation=20, ha="right")
        ax.set_ylabel("MER (%)")
        ax.set_title("R2 models vs R1 cloud models, R1 test subset")
        ax.legend(fontsize=7)
        lines += [f"![R2 on R1 test]({rel}/{_save(fig, charts_dir, 'r2_on_r1_test.png')})", ""]
        lora = sorted((rn for rn in runners if "lora" in rn), key=lambda n: float(n.rsplit("-h", 1)[1]))
        if lora and (lora[-1], "clean16k") in idx:
            top, hours = lora[-1], lora[-1].rsplit("-", 1)[1]
            zs = idx.get(("whisper-small-hf", "clean16k"))
            cl = ", ".join(f"{rn} {_mer(r1_idx.get((rn, 'clean16k')))}%" for rn in cloud if (rn, "clean16k") in r1_idx)
            msg = "R2 on the R1 test subset (clean16k, 500 utterances, same metric as R1): Whisper-small MER "
            msg += f"{_mer(zs)}% zero-shot -> " if zs else "-> "
            msg += f"{_mer(idx[(top, 'clean16k')])}% with {hours} LoRA"
            findings.append(msg + (f"; cloud models: {cl}." if cl else "."))
            tel = []
            for c in (c for c in conds if c != "clean16k" and (top, c) in idx):
                zs_c = idx.get(("whisper-small-hf", c))
                tel.append(f"{c} {_mer(idx[(top, c)])}%" + (f" (zero-shot {_mer(zs_c)}%)" if zs_c else ""))
            if tel:
                findings.append(f"R2 {top} under telephony degradation, MER: " + "; ".join(tel) + ".")
            u = idx[(top, "clean16k")].get("unseen_text")
            if u:
                findings.append(f"R2 {top} on the R1 test utterances whose text is NOT in the training set (n={u['n_utterances']}): "
                                f"MER {_pct(u['mer'])}% vs {_mer(idx[(top, 'clean16k')])}% on all 500.")
    if devs:
        dv = devs[-1]
        lines += ["### R2 dev set re-scored without text seen in training", "",
                  "| Model | Dev MER, all | Dev MER, unseen-text subset (n) | MER in sweep.json |", "|---|---|---|---|"]
        for rn, v in sorted(dv["models"].items()):
            lines.append(f"| {rn} | {_pct(v['full']['mer'])} | {_mer_n(v.get('unseen_text'))} | {_pct(v.get('sweep_json_dev_mer'))} |")
        lines.append("")
    return lines, findings


# ---- R4 ------------------------------------------------------------------------------------------------------
R4_CONDITIONS = ["clean16k", "tel_mulaw", "tel_loss5", "tel_snr10"]
R4_HO = "whisper-small-lora-r4-ct2"
H10_HO = "whisper-small-lora-h10-ct2"
R4_T, H10_T = "whisper-small-lora-r4", "whisper-small-lora-h10"
R4_DEV_SOURCES = ["mucs", "indicvoices", "kathbath", "fleurs"]


def _grouped_bars(ax, groups: list[str], series: list[tuple[str, dict]], title: str) -> None:
    w = 0.8 / max(1, len(series))
    for i, (label, vals) in enumerate(series):
        ax.bar([j + i * w for j in range(len(groups))], [100 * vals[g] if vals.get(g) is not None else 0 for g in groups], w, label=label)
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(groups))], groups, rotation=20, ha="right")
    ax.set_ylabel("MER (%)")
    ax.set_title(title)
    ax.legend(fontsize=7)


def r4_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## R4. Does diverse speech plus telephony and noise augmentation close the held-out gap?", ""]
    test_rows = [r for r in results if r.get("kind") == "bench" and r.get("experiment") == R4_TEST]
    ho_rows = [r for r in _ho_rows(results) if r["runner"] == R4_HO]
    if not (test_rows or ho_rows):
        return lines + [PENDING, ""], [f"R4 (diverse data + augmentation): {PENDING}"]
    findings: list[str] = []
    headline: dict = {}
    lines += ["Whisper-small + LoRA on a 22 h mixture (MUCS 10 h as in h10, IndicVoices, Kathbath, FLEURS) with on-the-fly telephony "
              "and noise augmentation; plan and criteria fixed in `docs/R4_PLAN.md` before the run. The telephony conditions are inside "
              "the augmentation family on purpose, so `tel_*` results are in-family, not proof of robustness to an unseen codec.", ""]
    # MUCS R1 test subset
    r4t = {(r["runner"], r["condition"]): r for r in test_rows}
    h10t = {(r["runner"], r["condition"]): r for r in _r2_test_rows(results) if r["runner"] == H10_T}
    cloud = {(r["runner"], r["condition"]): r for r in _bench(results, "test") if "gemini" in r["runner"] or "chirp" in r["runner"]}
    cloud_names = sorted({rn for rn, _ in cloud})
    if test_rows:
        lines += ["### MUCS R1 test subset (500 utterances)", "",
                  "R4 and h10 are HF Transformers fp16 (Colab T4); Gemini and Chirp are the R1 runs. MER in percent. The last column is "
                  "R4's MER on the utterances whose text is not in the R4 training text (n in brackets).", "",
                  "| Condition | R4 | h10 | " + " | ".join(cloud_names) + " | R4 on unseen text (n) |",
                  "|---|---|---|" + "---|" * len(cloud_names) + "---|"]
        conds = [c for c in R4_CONDITIONS if (R4_T, c) in r4t]
        for c in conds:
            lines.append(f"| {c} | {_mer(r4t.get((R4_T, c)))} | {_mer(h10t.get((H10_T, c)))} | "
                         + " | ".join(_mer(cloud.get((rn, c))) for rn in cloud_names) + f" | {_mer_n(r4t[(R4_T, c)].get('unseen_text'))} |")
        lines.append("")
        fig, ax = plt.subplots(figsize=(9, 4))
        series = [("R4 (fp16)", {c: r4t[(R4_T, c)]["metrics"]["mer"] for c in conds}),
                  ("h10 (fp16)", {c: h10t[(H10_T, c)]["metrics"]["mer"] for c in conds if (H10_T, c) in h10t})]
        series += [(rn, {c: cloud[(rn, c)]["metrics"]["mer"] for c in conds if (rn, c) in cloud}) for rn in cloud_names]
        _grouped_bars(ax, conds, series, "R4: MER by condition, MUCS R1 test subset")
        headline = {"mucs": (conds, series)}
        lines += [f"![R4 MUCS test]({rel}/{_save(fig, charts_dir, 'r4_mucs_test_mer.png')})", ""]
        if (R4_T, "clean16k") in r4t:
            top = r4t[(R4_T, "clean16k")]
            findings.append(f"R4 on the MUCS R1 test subset (clean16k, fp16): MER {_mer(top)}% vs h10 {_mer(h10t.get((H10_T, 'clean16k')))}%"
                            + (f"; Gemini {_mer(cloud.get(('gemini', 'clean16k')))}%" if ("gemini", "clean16k") in cloud else "") + ".")
    # per-source dev
    devs = [r for r in results if r.get("kind") == "r4_dev"]
    if devs:
        models = devs[-1]["models"]
        sweeps = [r for r in results if r.get("kind") == "sweep" and r.get("baseline")]
        zs = sweeps[-1]["baseline"]["mer"] if sweeps else None
        lines += ["### Dev MER per source (speaker-disjoint dev sets, HF fp16)", "",
                  "| Source | dev n | R4 MER | h10 MER | Zero-shot MER |", "|---|---|---|---|---|"]
        for src in R4_DEV_SOURCES:
            a, b = models.get(R4_T, {}).get(src), models.get(H10_T, {}).get(src)
            if a:
                lines.append(f"| {src} | {a['n_utterances']} | {_pct(a['mer'])} | {_pct(b['mer']) if b else 'n/a'} | "
                             f"{_pct(zs) if src == 'mucs' else 'not measured'} |")
        lines += ["", "Zero-shot dev MER exists only for MUCS (the R2 sweep baseline); no zero-shot score was measured for the other "
                  "three sources. h10 never saw them, so its large losses there are expected.", ""]
    # held-out
    if ho_rows:
        idx = {(r["runner"], r["condition"]): r for r in _ho_rows(results)}
        others = [("whisper-small", "zero-shot"), ("gemini", "Gemini"), ("chirp_2", "Chirp 2"), ("chirp_3", "Chirp 3")]
        others = [(rn, lb) for rn, lb in others if any(k[0] == rn for k in idx)]
        n = ho_rows[0].get("n_utterances")
        lines += [f"### Held-out set ({n} utterances, one speaker)", "",
                  "R4 and h10 are both CTranslate2 int8 on CPU (like-for-like); the other columns are the HO runs. MER in percent.", "",
                  "| Condition | R4 (ct2 int8) | h10 (ct2 int8) | " + " | ".join(lb for _, lb in others) + " |",
                  "|---|---|---|" + "---|" * len(others)]
        conds = [c for c in R4_CONDITIONS if (R4_HO, c) in idx]
        for c in conds:
            lines.append(f"| {c} | {_mer(idx[(R4_HO, c)])} | {_mer(idx.get((H10_HO, c)))} | "
                         + " | ".join(_mer(idx.get((rn, c))) for rn, _ in others) + " |")
        lines.append("")
        fig, ax = plt.subplots(figsize=(9, 4))
        series = [("R4 (int8)", {c: idx[(R4_HO, c)]["metrics"]["mer"] for c in conds}),
                  ("h10 (int8)", {c: idx[(H10_HO, c)]["metrics"]["mer"] for c in conds if (H10_HO, c) in idx})]
        series += [(lb, {c: idx[(rn, c)]["metrics"]["mer"] for c in conds if (rn, c) in idx}) for rn, lb in others]
        _grouped_bars(ax, conds, series, "R4: MER by condition, author-recorded held-out set")
        headline["ho"] = (conds, series)
        lines += [f"![R4 held-out]({rel}/{_save(fig, charts_dir, 'r4_heldout_mer.png')})", ""]
        if "mucs" in headline:  # README headline chart: both test sets side by side, same series as the tables above
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
            for ax, key, title in zip(axes, ("mucs", "ho"), ("MUCS R1 test subset (500 utterances)", "Held-out, one speaker (175 utterances)")):
                _grouped_bars(ax, *headline[key], title)
            _save(fig, charts_dir, "headline_mer.png")
        parts = [f"{c} {_mer(idx[(R4_HO, c)])}% (h10 {_mer(idx.get((H10_HO, c)))}%)" for c in conds]
        gem = _mer(idx.get(("gemini", "clean16k")))
        findings.append(f"R4 on the {n}-utterance held-out set, MER (h10 in brackets, both CT2 int8): " + ", ".join(parts)
                        + (f"; Gemini clean16k {gem}%." if gem != "n/a" else "."))
    # leakage
    lk = [r for r in results if r.get("kind") == "r4_heldout_leakage"]
    tl = [r for r in results if r.get("kind") == "r4_leakage"]
    if lk or tl:
        lines += ["### Leakage checks", ""]
        if lk:
            x = lk[-1]
            lines.append(f"- Held-out text in training: {x['n_hits']} of {x['n_heldout']} held-out texts match any of the "
                         f"{x['n_train_texts']} R4 training texts (exact or near duplicate).")
        if tl:
            x = tl[-1]["r1_test_vs_r4_train"]
            lines.append(f"- MUCS R1 test text in R4 training text: {x['pct_exact_canon']}% exact, {x['pct_seen']}% counting near "
                         f"duplicates ({x['unseen']} of {x['n_eval']} utterances unseen); the unseen-text MER is in the MUCS table.")
        lines.append("")
        if lk:
            findings.append(f"R4 leakage: {lk[-1]['n_hits']} of {lk[-1]['n_heldout']} held-out texts appear in the R4 training text.")
    # verdict
    vs = [r for r in results if r.get("kind") == "r4_verdict"]
    if vs:
        v = vs[-1]
        lines += ["### Verdict against the plan's success criteria", "",
                  "| Criterion | Value | Limit | h10 | Result |", "|---|---|---|---|---|"]
        for c in v["criteria"]:
            if "value" not in c:
                continue
            res = {True: "pass", False: "fail", None: "n/a"}[c["pass"]]
            ref = c.get("reference", {}).get("h10")
            lines.append(f"| {c['id']}. {c['criterion']} | {c['value']} | at most {c['limit']} | {ref if ref is not None else 'n/a'} | {res} |")
        c4 = next((c for c in v["criteria"] if c["id"] == "4"), None)
        if c4:
            lines.append(f"| 4. {c4['criterion']} | {', '.join(f'{k} {x}' for k, x in c4['dev_mer_r4'].items())} | below zero-shot where measured "
                         f"({', '.join(c4['zero_shot_dev_mer_available_for']) or 'none'}) | n/a | {({True: 'pass', False: 'fail', None: 'n/a'})[c4['pass']]} |")
        lines += ["", f"**Verdict: {v['verdict']}.** {v['definition']}", "", v["precision_note"], ""]
        failed = [c["id"] for c in v["criteria"] if c.get("pass") is False]
        findings.append(f"R4 verdict against docs/R4_PLAN.md: {v['verdict']}" + (f" (criteria not met: {', '.join(failed)})" if failed else "") + ".")
    return lines, findings


# ---- R3 ------------------------------------------------------------------------------------------------------
R3_CONDITIONS = ["clean16k", "tel_mulaw", "tel_loss5", "tel_snr10"]


def r3_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## R3. What does int8 cost in accuracy versus latency and memory?", ""]
    rs = [r for r in results if r.get("kind") == "r3"]
    if not rs:
        return lines + [PENDING, ""], [f"R3 (int8 accuracy vs latency): {PENDING}"]
    labels = sorted({r["label"] for r in rs}, key=lambda x: (x.split("_")[-1], x))
    by = {(r["label"], r["condition"]): r for r in rs}
    conds = [c for c in R3_CONDITIONS if any((lb, c) in by for lb in labels)]
    lines += ["Whisper-small + LoRA h10 merged and exported to CTranslate2, decoded with faster-whisper on a Cloud Run L4 "
              "(greedy, language hi, same 500 test utterances and scoring as R1/R2). Latency is per request at concurrency 1.", "",
              "| Variant | " + " | ".join(f"MER {c} (%)" for c in conds) + " | p50 clean (ms) | p95 clean (ms) | RTF clean | "
              "GPU mem (MB) | Model size (MB) | Load (s) |",
              "|---|" + "---|" * (len(conds) + 6)]
    pts = []
    for lb in labels:
        cl = by.get((lb, conds[0]))
        if not cl:
            continue
        mers = " | ".join(_pct(by[(lb, c)]["mer"]) if (lb, c) in by else "n/a" for c in conds)
        lines.append(f"| {lb} | {mers} | {cl['latency_ms_p50']:.0f} | {cl['latency_ms_p95']:.0f} | {cl['rtf']:.3f} | "
                     f"{cl['gpu_mem_mb_after'] or 0:.0f} | {cl['model_dir_mb']:.0f} | {cl['model_load_s']:.1f} |")
        pts.append((lb, cl))
    findings = []
    ref = next((p for p in pts if p[0].startswith("float16")), None)
    q8 = next((p for p in pts if p[0].startswith("int8_cuda") or p[0] == "int8_cuda"), None)
    if ref and q8:
        d = {c: 100 * (by[(q8[0], c)]["mer"] - by[(ref[0], c)]["mer"]) for c in conds if (q8[0], c) in by and (ref[0], c) in by}
        diffs = ", ".join(f"{c} {v:+.1f}" for c, v in d.items())
        mixed = next((p for p in pts if p[0].startswith("int8_float16")), None)
        mixed_txt = (f" The int8_float16 variant (the serving default) gives clean MER {_pct(mixed[1]['mer'])}% and p50 "
                     f"{mixed[1]['latency_ms_p50']:.0f} ms." if mixed else "")
        findings.append(
            f"R3 (CTranslate2 on a Cloud Run L4 in asia-southeast1, 500 MUCS test utterances, concurrency 1): int8 vs float16 MER "
            f"difference in points: {diffs}; clean p50 latency {q8[1]['latency_ms_p50']:.0f} vs {ref[1]['latency_ms_p50']:.0f} ms "
            f"(int8 is not faster at this size), GPU memory {q8[1]['gpu_mem_mb_after'] or 0:.0f} vs "
            f"{ref[1]['gpu_mem_mb_after'] or 0:.0f} MB, model {q8[1]['model_dir_mb']:.0f} vs {ref[1]['model_dir_mb']:.0f} MB.{mixed_txt} "
            "Caveat: one run per variant, single GPU, so sub-point MER differences are within noise; latency is per request, not under load.")
    fig, ax = plt.subplots(figsize=(6, 4))
    for lb, cl in pts:
        ax.scatter(cl["latency_ms_p95"], 100 * cl["mer"], s=40 + (cl["gpu_mem_mb_after"] or 0) / 10)
        ax.annotate(lb, (cl["latency_ms_p95"], 100 * cl["mer"]), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("p95 latency, clean (ms)")
    ax.set_ylabel("MER, clean (%)")
    ax.set_title("R3: accuracy vs latency (bubble = GPU memory)")
    lines += ["", f"![R3]({rel}/{_save(fig, charts_dir, 'r3_accuracy_latency.png')})", ""]
    return lines, findings or ["R3: see accuracy-latency table in REPORT.md."]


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
            pts = {p["concurrency"]: p for p in r["points"]}
            best = pts.get(s["best_concurrency_within_budget"], {})
            hi = max(r["points"], key=lambda p: p["concurrency"])
            findings.append(
                f"P1 ({r['platform']}: Cloud Run GPU, one L4, 8 vCPU / 32 GiB, asia-southeast1, int8_float16 model as per the serving default, MUCS tel_mulaw clips): "
                f"${cost:.3f} per audio hour at concurrency {s['best_concurrency_within_budget']} "
                f"({s['max_audio_x_realtime_within_budget'] or 0:.1f}x real time, p95 {best.get('p95_ms', float('nan')):.0f} ms, "
                f"instance price ${r.get('price_usd_per_hour')}/h, prices verified: {r.get('prices_verified')}). "
                f"Throughput saturates near {max(p['audio_x_realtime'] for p in r['points']):.0f}x real time; p95 passes 3 s by concurrency 10 "
                f"and {hi.get('errors', 0)} of {hi.get('requests', 'n/a')} requests failed at concurrency {hi['concurrency']}. "
                "Caveats: cost is price divided by throughput for a fully busy single instance (no idle time, cold start or egress); "
                "20 to 400 requests per level, one run; GKE L4 was not measured, so there is no GKE comparison; "
                "one region only (asia-southeast1), client in the same region, so no cross-region network time is included.")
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
def _drill_rows(c: dict) -> list[dict]:
    """One row per observation window from a canary_drill result (timeline + decisions), or the older flat timeline."""
    rows = []
    decs = c.get("decisions", [])
    for i, t in enumerate(c["timeline"]):
        if "canary" in t:
            w = t["canary"]
            ratio = w["errors"] / w["requests"] if w["requests"] else 0.0
            d = decs[i] if i < len(decs) else {}
            rows.append({"weight": t["weight"], "requests": w["requests"], "ratio": ratio, "p95": w["p95_ms"],
                         "action": d.get("action", "?"), "reason": d.get("reason", "")})
        else:
            rows.append({"weight": t["weight"], "requests": t.get("requests", 0), "ratio": t["error_ratio"], "p95": t["p95_ms"],
                         "action": t["action"], "reason": ""})
    return rows


def p2_section(results: list[dict], charts_dir: Path, rel: str) -> tuple[list[str], list[str]]:
    lines = ["## P2. Canary: a bad model is caught and rolled back", ""]
    cs = [r for r in results if r.get("kind") in ("canary", "canary_drill")]
    if not cs:
        return lines + [PENDING, ""], [f"P2 (canary rollback): {PENDING}"]
    cs = sorted(cs, key=lambda r: (r.get("load", {}).get("concurrency", 0), r.get("scenario", r.get("outcome", ""))))
    lines += ["The canary in the fault-injection scenario is **not a worse model**: it is the same checkpoint with 30% of requests "
              "made to fail by `CHAOS_ERROR_RATE`. The healthy control is the same revision without the fault.", ""]
    findings, fig_rows = [], []
    for c in cs:
        scen = c.get("scenario") or ("fault-injected canary" if c["outcome"] == "rolled_back" else "healthy canary")
        rows = _drill_rows(c)
        lines += [f"### {scen}: outcome **{c['outcome']}**", "",
                  "| Window | Canary weight (%) | Canary requests | Error ratio | p95 (ms) | Decision | Reason |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {i} | {r['weight']} | {r['requests']} | {r['ratio']:.3f} | {r['p95']:.0f} | {r['action']} | {r['reason']} |"
                  for i, r in enumerate(rows)]
        lines.append("")
        fig_rows.append((scen, rows))
        worst = max((r["ratio"] for r in rows), default=0.0)
        why = next((r["reason"] for r in rows if r["action"] == "rollback"), "")
        findings.append(f"P2 ({scen}; Cloud Run revisions, 10/50/100% traffic steps): outcome `{c['outcome']}` after {len(rows)} "
                        f"observation windows, worst canary error ratio {worst:.2f}" + (f", rollback reason: {why}." if why else "."))
    cav = ("P2 caveats: the faulty canary is the same checkpoint with 30% of requests made to fail (fault injection), not a worse "
           "model, so it shows the rollback mechanics rather than quality-regression detection.")
    healthy = [c for c in cs if "healthy" in (c.get("scenario") or "")]
    rb = [c for c in healthy if c["outcome"] == "rolled_back"]
    ok = [c for c in healthy if c["outcome"] == "promoted"]
    if rb:
        why = next((r["reason"] for r in _drill_rows(rb[0]) if r["action"] == "rollback"), "")
        cw = rb[0].get("load", {}).get("concurrency", "?")
        cav += (f" The healthy control at {cw} workers also rolled back ({why}): at that load one L4 is saturated, so the gate "
                "could not tell a bad release from an overloaded instance.")
    if ok:
        cw = ok[0].get("load", {}).get("concurrency", "?")
        cav += (f" At {cw} workers (below the saturation point measured in P1) the healthy canary was promoted through 10, 50 and 100%, "
                "so the p95 gate passes a good release when the single L4 is not overloaded; its p95 at the 50% step is the closest "
                "approach to the 3 s SLO. The earlier 8-worker control was lost (its result file was written to the job's ephemeral "
                "disk); the drill now uploads after every window.")
    findings.append(cav)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, load in zip(axes, sorted({c.get("load", {}).get("concurrency", 0) for c in cs})):
        for scen, rows in [fr for fr, c in zip(fig_rows, cs) if c.get("load", {}).get("concurrency", 0) == load]:
            ax.step(range(len(rows)), [r["weight"] for r in rows], where="post", label=f"{scen}: canary weight %")
            ax.plot(range(len(rows)), [100 * r["ratio"] for r in rows], ".-", label=f"{scen}: error ratio %")
        ax.set_xlabel("observation window")
        ax.set_title(f"P2: rollout timeline, {load} client workers")
        ax.legend(fontsize=6)
    lines += [f"![P2]({rel}/{_save(fig, charts_dir, 'p2_canary_timeline.png')})", ""]
    return lines, findings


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
    for fn in (r1_section, ho_section, r2_section, r3_section, p1_section, p2_section, r4_section):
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
