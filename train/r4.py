"""R4, Colab side: Whisper-small LoRA on a diverse Hindi/Hinglish mixture with telephony and noise augmentation.

Question: does more varied speech plus on-the-fly telephony/noise augmentation close the gap on the author's held-out
conversational recordings (R2's h10 adapter: MER 25.6 clean, 32.9 G.711, 65.6 noise vs Gemini 9.6 / 10.2 / 12.0) without losing
the MUCS gain (R1 test subset MER 33.9 for h10)? Full design, success criteria and licences: docs/R4_PLAN.md.

What `colab_main` does, in order (embedded in build/colab_r4_cell.py by train/make_r4_cell.py):
  1. data   MUCS train (same utterances as R2's h10) + IndicVoices / Kathbath / FLEURS Hindi streamed from Hugging Face + DEMAND
            noise; speaker-disjoint dev per source; hard asserts: no R1 test id, no MUCS dev utterance in train, no held-out prompt
            text (canonical or near-duplicate) in train or dev.
  2. train  same LoRA config as h10 (r32 q/v, lr 1e-3, 3 epochs), augmentation on ~50 percent of samples, checkpointed to Drive.
  3. dev    per source dev MER for the R4 adapter (and h10 if its adapter is on Drive) so a drop on any source is visible.
  4. R1     the R1 test subset, 4 conditions, same code as the R2 follow-up (train/eval_r2.py) -> result JSONs in the R1 schema.
  5. zip    small files only. The held-out set is NOT touched here: it is scored locally after the cloud export.
The author's recordings never reach Colab. The Hugging Face token is read with getpass (or Colab Secrets), passed as an argument
and never written to disk, Drive or the zip.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path

from train import eval_r2, lora_whisper, r4_aug, r4_data

EXPERIMENT = "R4"
RUNNER = "whisper-small-lora-r4"
LOCAL_RUNNER = "whisper-small-lora-r4-ct2"  # name of the local CTranslate2 int8 run on the held-out set (bench/ho.py)
H10_RUNNER = "whisper-small-lora-h10"
MUCS_HOURS = 10.0
MUCS_DEV = 300
EPOCHS = 3
SEED = 20261206
# Throughput: R2's measured T4 speed (results/r2/sweep.json: 6040 utterances x 3 epochs in 47.8 min = 6.3 utt/s). Augmentation runs on
# the CPU data-loader workers; the 10 percent slowdown is an ASSUMPTION until the first R4 run prints the measured speed.
T4_UTT_PER_S = 6.3
AUG_SLOWDOWN = 0.9
# Assumed mean utterance length per source (seconds), used only to forecast utterance counts before the fetch.
ASSUMED_MEAN_S = {"indicvoices": 7.0, "kathbath": 6.0, "fleurs": 12.0}
MIN_PER = {"setup": 4, "mucs_prep": 40, "hf_fetch": 25, "demand": 4, "test_archive": 5, "degrade": 3}
DEC_S_PER_UTT = 0.25  # as eval_r2.ASSUMED_S_PER_UTT["adapter"]


# ---------------------------------------------------------------- estimates -------------------------------------------------
def expected_utts(sources: tuple[str, ...] = r4_data.HF_SOURCES, mucs_utts: int = 6040) -> dict[str, int]:
    out = {"mucs": mucs_utts}
    for s in sources:
        out[s] = int(r4_data.SPECS[s].train_hours * 3600 / ASSUMED_MEAN_S[s])
    return out


def estimate(n_train: int, n_dev: int, epochs: int = EPOCHS, with_h10_dev: bool = True) -> dict:
    """Forecast of the T4 session in minutes (all assumptions listed in the module constants)."""
    train = n_train * epochs / (T4_UTT_PER_S * AUG_SLOWDOWN) / 60.0
    dev = n_dev * DEC_S_PER_UTT * (2 if with_h10_dev else 1) / 60.0
    r1 = 4 * 500 * DEC_S_PER_UTT / 60.0
    parts = {**MIN_PER, "train": round(train, 1), "dev_decode": round(dev, 1), "r1_test_decode": round(r1, 1)}
    return {"parts_min": parts, "total_min": round(sum(parts.values()), 1), "total_h": round(sum(parts.values()) / 60.0, 2)}


def print_estimate(label: str, n_train: int, n_dev: int, with_h10_dev: bool = True) -> dict:
    e = estimate(n_train, n_dev, with_h10_dev=with_h10_dev)
    print(f"[{label}] {n_train} training utterances x {EPOCHS} epochs; forecast for a free T4: about {e['total_h']:.1f} h "
          f"({', '.join(f'{k} {v:g} min' for k, v in e['parts_min'].items())}). Assumed speeds "
          f"({T4_UTT_PER_S:g} utt/s x {AUG_SLOWDOWN:g} from R2, fetch and decode times guessed); measured values print as it goes.",
          flush=True)
    return e


# ---------------------------------------------------------------- token -----------------------------------------------------
def get_hf_token() -> str:
    """Colab Secrets (key HF_TOKEN) if set, else a hidden prompt. Returned only to the caller; never printed or stored."""
    try:
        from google.colab import userdata

        t = userdata.get("HF_TOKEN")
        if t:
            return t.strip()
    except Exception:
        pass
    import getpass

    return getpass.getpass("Paste your Hugging Face READ token (hidden; kept in memory only, never saved): ").strip()


# ---------------------------------------------------------------- data ------------------------------------------------------
def prepare_mucs(work: str | Path, out: str | Path, r1_ids_path: str | Path, expect: dict | None) -> list[dict]:
    """Same call as the R2 training cell (10 h, 300 dev utterances, seed 20261206), so the utterances are R2's h10 set."""
    from train import colab_prep

    out = Path(out)
    if not (out / "manifest.jsonl").exists():
        raw = colab_prep.extract(colab_prep.download(colab_prep.URLS, work), Path(work) / "extracted")
        colab_prep.prepare(raw, out, r1_ids_path, MUCS_HOURS, MUCS_DEV, SEED)
        arch = Path(work) / colab_prep.ARCHIVE
        if arch.exists():
            arch.unlink()  # free 7 GB of Colab disk; the extracted tree is kept
    rows = [json.loads(x) for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        r["source"] = "mucs"
    dev = [r for r in rows if r["split"] == "dev"]
    train = [r for r in rows if r["split"] == "train"]
    if expect:
        d = lora_whisper.ids_digest(dev)
        if expect.get("dev_ids_sha1") and d != expect["dev_ids_sha1"]:
            raise AssertionError(f"MUCS dev set differs from R2's ({d} != {expect['dev_ids_sha1']})")
        n10 = (expect.get("n_train_utts") or {}).get("10")
        h10 = lora_whisper.select_hours(train, 10.0, SEED)
        if n10 and len(h10) != n10:
            raise AssertionError(f"MUCS train selection is {len(h10)} utterances, R2's h10 had {n10}")
        print(f"MUCS: dev id digest {d} and the {len(h10)} training utterances match R2's h10", flush=True)
    return rows


def assemble(work: str | Path, r1_ids_path: str | Path, prompts_path: str | Path, expect: dict | None, token: str | None,
             sources: tuple[str, ...] = r4_data.HF_SOURCES, skip_unavailable: bool = False, log=print) -> dict:
    """Fetch every source, apply the leakage guards, return {'records', 'report', 'demand_dir', 'dropped_prompt_leaks'}."""
    work = Path(work)
    r1_ids = json.loads(Path(r1_ids_path).read_text(encoding="utf-8"))["ids"]
    prompts = r4_data.load_prompts(prompts_path)
    report: dict = {"seed": SEED, "sources": {}, "skipped": {}}
    pre = r4_data.preflight(token, sources) if sources else {}
    bad = {k: v for k, v in pre.items() if v != "ok"}
    if bad and not skip_unavailable:
        raise SystemExit("Cannot read these gated datasets with your token:\n" + "\n".join(f"  {k}: {v}" for k, v in bad.items()) +
                         "\nFix it and run the cell again, or set SKIP_UNAVAILABLE = True to train without them (the report then says so).")
    use = tuple(s for s in sources if s not in bad)
    report["skipped"] = bad

    recs = prepare_mucs(work / "mucs_dl", work / "mucs", r1_ids_path, expect)
    report["sources"]["mucs"] = {"licence": "CC BY-SA 4.0", "repo": "OpenSLR SLR104 train archive"}
    for s in use:
        spec = r4_data.SPECS[s]
        log(f"\n--- {s}: streaming {spec.repo} ({spec.config}), target {spec.train_hours:g} h train + {spec.dev_utts} dev utterances")
        t0 = time.time()
        got, st = r4_data.build_source(spec, r4_data.hf_rows(spec, token), work / s, SEED, log=log)
        st["fetch_minutes"] = round((time.time() - t0) / 60.0, 1)
        report["sources"][s] = st
        log(f"{s}: {st['train']['kept']} train utts = {st['train']['hours']:.2f} h, {st['train']['speakers']} speakers; "
            f"{st['dev']['kept']} dev utts; Latin-word share {st['latin_word_share_train']:.3f}; {st['fetch_minutes']} min")
        for r in got[:3]:
            log(f"   sample: {r['text'][:90]}")
        recs += got

    n0 = len(recs)
    recs, dropped = r4_data.filter_prompt_leaks(recs, prompts)
    report["dropped_prompt_leaks"] = [{"id": r["id"], "source": r["source"]} for r in dropped]
    r4_data.assert_split_hygiene(recs, r1_ids, {r["id"] for r in recs if r["source"] == "mucs" and r["split"] == "dev"})
    r4_data.assert_no_prompt_leak(recs, prompts)
    log(f"\nLEAKAGE GUARDS PASSED: {n0} candidate utterances, {len(dropped)} dropped for matching a held-out prompt, none left; "
        f"no R1 test id; MUCS dev not in train; no speaker in two splits ({len(prompts)} prompts checked)")
    report["mixture"] = r4_data.mixture_stats(recs)
    report["leakage_guards"] = {"r1_ids_checked": len(r1_ids), "prompts_checked": len(prompts), "r1_id_overlap": 0,
                                "prompt_text_overlap": 0, "speaker_overlap": 0}
    demand = r4_data.fetch_demand(work / "demand")
    report["noise"] = {"demand_sets": list(r4_data.DEMAND_SETS) if demand else [], "demand_available": bool(demand),
                       "synthetic": ["white", "pink", "babble"]}
    return {"records": recs, "report": report, "demand_dir": demand}


# ---------------------------------------------------------------- training / evaluation ---------------------------------------
def make_augmenter(train_recs: list[dict], demand_dir: str | Path | None, seed: int = SEED, cfg: r4_aug.AugConfig | None = None):
    speech = [r["audio"] for r in train_recs]
    return r4_aug.Augmenter(r4_aug.NoiseBank.from_dirs(demand_dir, speech), cfg, seed)


def train_arm(train_recs: list[dict], out: str | Path, augmenter, base_model: str = "openai/whisper-small", epochs: int = EPOCHS,
              seed: int = SEED, save_steps: int = 200, **kw) -> dict:
    """Train the R4 adapter into `out` (Drive). Resumable: finished runs are skipped, interrupted ones continue from a checkpoint."""
    out = Path(out)
    done = out / "train_summary.json"
    if done.exists() and (out / "adapter_config.json").exists():
        print(f"R4 adapter already trained: {done}", flush=True)
        return json.loads(done.read_text(encoding="utf-8"))
    s = lora_whisper.train("", 0.0, str(out), base_model, epochs, seed, train_recs=train_recs, eval_recs=[], augment=augmenter,
                           save_steps=save_steps, **kw)
    s["mixture_utts"] = len(train_recs)
    done.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    for ck in out.glob("checkpoint-*"):
        shutil.rmtree(ck, ignore_errors=True)
    return s


def dev_by_source(recs: list[dict]) -> dict[str, list[dict]]:
    return {s: [r for r in recs if r["source"] == s and r["split"] == "dev"] for s in sorted({r["source"] for r in recs})}


def dev_eval(dev: dict[str, list[dict]], runners: dict[str, Path | None], out_dir: str | Path, base_model: str = "openai/whisper-small",
             batch_size: int = 16, loader=None, log=print, fname: str = "dev_r4.json") -> dict:
    """Dev MER per (runner, source). `runners` maps a name to an adapter dir (None = zero-shot). Hypotheses are cached on `out_dir`."""
    loader = loader or eval_r2.load_model
    out_dir = Path(out_dir)
    (out_dir / "hyps").mkdir(parents=True, exist_ok=True)
    path = out_dir / fname
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"kind": "r4_dev", "experiment": EXPERIMENT, "models": {}}
    for name, adapter in runners.items():
        model = processor = None
        for src, recs in dev.items():
            if not recs:
                continue
            hp = out_dir / "hyps" / f"{name}__{src}__dev.json"
            if hp.exists():
                hyps = json.loads(hp.read_text(encoding="utf-8"))["hyps"]
            else:
                if model is None:
                    log(f"[dev {name}] loading model" + (f" + adapter {adapter}" if adapter else ""))
                    model, processor = loader(base_model, adapter)
                t0 = time.time()
                h = lora_whisper.transcribe(model, processor, recs, batch_size)
                hyps = {r["id"]: x for r, x in zip(recs, h, strict=True)}
                hp.write_text(json.dumps({"seconds": time.time() - t0, "hyps": hyps}, ensure_ascii=False), encoding="utf-8")
            sc = lora_whisper.score_hyps([r["text"] for r in recs], [hyps[r["id"]] for r in recs])
            res["models"].setdefault(name, {})[src] = sc
            log(f"  dev {name:26s} {src:12s} n={sc['n_utterances']:4d} WER {sc['wer']:.3f} MER {sc['mer']:.3f}")
            path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        if model is not None:
            eval_r2._free(model)
    return res


def r1_test_eval(work: str | Path, out_dir: str | Path, adapter: str | Path, train_recs: list[dict], r1_ids_path: str | Path,
                 base_model: str = "openai/whisper-small", log=print, runner: str = RUNNER) -> list[dict]:
    """The R1 test subset, 4 conditions, for the R4 adapter (same code and decoding as the R2 follow-up). Also writes the text-overlap
    block (unseen vs seen text relative to the R4 training texts)."""
    work, out_dir = Path(work), Path(out_dir)
    from train import colab_prep

    test_urls = [u.replace(colab_prep.ARCHIVE, eval_r2.TEST_ARCHIVE) for u in colab_prep.URLS]
    arch = colab_prep.download(test_urls, work / "test_dl", eval_r2.TEST_EXPECTED_BYTES, eval_r2.TEST_ARCHIVE)
    raw = colab_prep.extract(arch, work / "test_dl" / "extracted")
    test = eval_r2.build_test_subset(raw, work / "test16k", r1_ids_path)
    log(f"R1 subset rebuilt: {len(test)} utterances, ids identical to mucs_r1_ids.json")
    degraded = work / "degraded"
    eval_r2.degrade_subset(test, degraded, eval_r2.CONDITIONS)
    idx = eval_r2.TextIndex([r["text"] for r in train_recs], [r["id"] for r in train_recs])
    stats, seen = eval_r2.overlap_stats(test, idx)
    (out_dir / "leakage_r4.json").write_text(json.dumps({"r1_test_vs_r4_train": stats, "seen_ids": sorted(seen),
                                                         "definition": "exact canonical or difflib >= 0.85 near duplicate"},
                                                        indent=1), encoding="utf-8")
    log(f"R1 test text vs R4 training text: {stats['pct_exact_canon']}% exact, {stats['pct_seen']}% exact or near "
        f"({stats['unseen']} unseen of {stats['n_eval']}); h10 had 9.2 / 13.4 percent")
    plan = [{"runner": runner, "hours": None, "adapter": str(adapter), "conditions": list(eval_r2.CONDITIONS)}]
    eval_r2.run_all(test_records=test, dev_records=[], seen_test=seen, seen_dev=set(), degraded_dir=degraded, adapters_dir=out_dir,
                    out_dir=out_dir, base_model=base_model, plan=plan, log=log,
                    extra_common={"experiment": "R4-test", "leakage": "leakage_r4.json"})
    return test


def make_zip(out: str | Path, zip_path: str | Path) -> Path:
    """Small files only: reports, dev scores, R1 result JSONs, hypotheses, the training texts. No audio, no adapter, no token."""
    out, zip_path = Path(out), Path(zip_path)
    keep = ["prep_report.json", "train_texts.txt", *(p.name for p in sorted(out.glob("dev_r4*.json")))]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for n in keep:
            if (out / n).exists():
                z.write(out / n, Path("r4") / n)
        for arm in ("adapter", "adapter_noaug"):
            if (out / arm / "train_summary.json").exists():
                z.write(out / arm / "train_summary.json", Path("r4") / f"train_summary_{arm}.json")
        for p in sorted((out / "eval").rglob("*.json")) if (out / "eval").exists() else []:
            z.write(p, Path("r4") / "eval" / p.relative_to(out / "eval"))
    return zip_path


def summary(out: str | Path) -> str:
    rows = []
    for p in sorted((Path(out) / "eval").glob("*__test.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        u = r.get("unseen_text") or {}
        rows.append(f"{r['runner']:24s} {r['condition']:10s} MER {100 * r['metrics']['mer']:5.1f}  WER {100 * r['metrics']['wer']:5.1f}"
                    f"  unseen-text MER {('%5.1f' % (100 * u['mer'])) if u else '  n/a'} (n={u.get('n_utterances', 0)})")
    return "\n".join(rows)


def colab_main(*, out: str = "/content/drive/MyDrive/bolobench_r4", r2_drive: str = "/content/drive/MyDrive/bolobench_r2",
               work: str = "/content/r4_work", repo: str = "/content/bolobench", base_model: str = "openai/whisper-small",
               expect: dict | None = None, skip_unavailable: bool = False, with_h10_dev: bool = True, sources: tuple[str, ...] = r4_data.HF_SOURCES,
               epochs: int = EPOCHS, no_augment: bool = False) -> Path:
    """The whole job. Returns the zip path. Re-running after a disconnect skips finished steps."""
    import shutil as _sh

    assert _sh.which("ffmpeg"), "ffmpeg missing (apt-get install -y ffmpeg)"
    out_p, work_p = Path(out), Path(work)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "eval").mkdir(exist_ok=True)
    r1_ids = Path(repo) / "data" / "manifests" / "mucs_r1_ids.json"
    prompts = Path(repo) / "data" / "prompts" / "hinglish_prompts.txt"
    adapter = out_p / ("adapter_noaug" if no_augment else "adapter")
    dev_name = "dev_r4_noaug.json" if no_augment else "dev_r4.json"
    t0 = time.time()

    def step(msg: str) -> None:
        print(f"\n=== {msg} ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)

    exp_u = expected_utts(sources)
    print_estimate("forecast before any download", sum(exp_u.values()), MUCS_DEV + sum(r4_data.SPECS[s].dev_utts for s in sources),
                   with_h10_dev)
    train_done = (adapter / "train_summary.json").exists() and (adapter / "adapter_config.json").exists()
    dev_done = (out_p / dev_name).exists() and (out_p / "prep_report.json").exists()
    token = None
    recs: list[dict] = []
    if not (train_done and dev_done):
        step("1/5 data: fetch, guards, mixture")
        token = get_hf_token() if sources else None
        a = assemble(work_p, r1_ids, prompts, expect, token, sources, skip_unavailable)
        token = None  # drop the reference; it was only ever passed as an argument
        recs, rep = a["records"], a["report"]
        (out_p / "prep_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_p / "train_texts.txt").write_text("\n".join(r["text"] for r in recs if r["split"] == "train") + "\n", encoding="utf-8")
        mix = rep["mixture"]
        print("\nper-source hours (train): " + ", ".join(f"{k} {v['train_hours']:.2f} h" for k, v in mix.items() if k != "_total")
              + f" | total {mix['_total']['train_hours']:.2f} h, {mix['_total']['train_utts']} utterances", flush=True)
        print_estimate("forecast with the real mixture", mix["_total"]["train_utts"], mix["_total"]["dev_utts"], with_h10_dev)
        train_recs = [r for r in recs if r["split"] == "train"]
        aug = None if no_augment else make_augmenter(train_recs, a["demand_dir"])
        if aug is not None:
            print(f"augmentation: p={aug.cfg.p}, noise types {aug.bank.available()}, SNR {aug.cfg.snr_lo:g}-{aug.cfg.snr_hi:g} dB, "
                  f"frame loss up to {aug.cfg.loss_max:.0%}", flush=True)
        step("2/5 training")
        s = train_arm(train_recs, adapter, aug, base_model, epochs, SEED)
        print(f"trained: {s['steps']} steps in {s['train_seconds'] / 60:.1f} min ({s['measured_utt_per_s']} utt/s measured; "
              f"R2 measured 6.3 without augmentation)", flush=True)
        step("3/5 dev sets per source")
        runners: dict[str, Path | None] = {RUNNER if not no_augment else RUNNER + "-noaug": adapter}
        if with_h10_dev and (Path(r2_drive) / "h10" / "adapter_config.json").exists():
            runners[H10_RUNNER] = Path(r2_drive) / "h10"
        dev_eval(dev_by_source(recs), runners, out_p, base_model, fname=dev_name)
    else:
        print("training and dev scoring are already done (Drive); skipping to the R1 test subset", flush=True)
        tx = (out_p / "train_texts.txt").read_text(encoding="utf-8").splitlines() if (out_p / "train_texts.txt").exists() else []
        recs = [{"id": f"t{i}", "text": t, "split": "train", "source": "x"} for i, t in enumerate(tx)]

    step("4/5 R1 test subset, 4 conditions")
    train_recs = [r for r in recs if r["split"] == "train"]
    r1_test_eval(work_p, out_p / "eval", adapter, train_recs, r1_ids, base_model,
                 runner=RUNNER + ("-noaug" if no_augment else ""))

    step("5/5 summary and zip")
    print(summary(out_p))
    zp = make_zip(out_p, "/content/bolobench_r4.zip")
    shutil.copy(zp, out_p / zp.name)
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min -> {zp} (also in Drive: {out_p / zp.name})")
    return zp
