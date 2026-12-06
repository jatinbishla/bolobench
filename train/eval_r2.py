"""R2 follow-up, Colab side: score the R2 adapters on the R1 test subset and check for text leakage.

Why: R2's numbers are on a dev set cut from the MUCS TRAIN archive, R1's are on a 500-utterance subset of the separate TEST
archive, so they are not comparable; and MUCS spoken-tutorial transcripts may repeat sentences between train and test, which
would flatter a fine-tune. This module (embedded into build/colab_eval_cell.py by train/make_eval_cell.py) does, in order:

  1. rebuild the R1 test subset (same seed, ids asserted equal to data/manifests/mucs_r1_ids.json) from the OpenSLR test archive
     and the R1 degradation conditions with data/degrade.py;
  2. rebuild the R2 train/dev selection exactly (or reuse /content/r2_data) and assert it matches results/r2/sweep.json
     (dev id digest and training-set sizes);
  3. leakage: exact and near-duplicate normalised sentence overlap, train vs R1 test refs and train vs R2 dev refs -> leakage.json;
  4. decode with the repo's R1 settings (greedy, language hi, loop collapse, bench.metrics) for whisper-small zero-shot and the
     h1/h2/h5/h10 adapters; write result JSONs in the R1 results schema (bench.results.new_bench_result) with the extra
     `unseen_text` block (same metrics on the utterances whose text is not in train) plus dev_rescore.json.

Everything is resumable: hypotheses are cached per (runner, condition) and finished result files are skipped.
The pure parts (leakage, scoring, schema, plan) are unit-tested; the whole flow was dry-run on CPU with whisper-tiny.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import shutil
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONDITIONS = ["clean16k", "tel_mulaw", "tel_loss5", "tel_snr10"]  # = bench.r1.CONDITIONS (tested)
DATASET = "mucs2021_hi_en_test_subset500"
EXPERIMENT = "R2-test"
ZERO_SHOT = "whisper-small-hf"  # same HF/PyTorch decode path as the adapters; R1's `whisper-small` is faster-whisper int8
TEST_ARCHIVE = "Hindi-English_test.tar.gz"
TEST_EXPECTED_BYTES = 443_929_204  # Content-Length seen on 2026-12-06; only a sanity check
NEAR_THRESHOLD = 0.85  # difflib ratio on canonical tokens at or above which two sentences count as near duplicates
CONTEXT_FREQ_CAP = 0.05  # tokens in more than this share of train sentences are not used to find near-duplicate candidates
# Assumed T4 decode cost (seconds per utterance, greedy, batch 16); the run prints the measured value as it goes.
ASSUMED_S_PER_UTT = {"zeroshot": 0.40, "adapter": 0.25}
ASSUMED_SETUP_MIN = {"pip_and_models": 4, "test_archive": 5, "degrade": 3, "train_prep": 14}


# ---------------------------------------------------------------- plan --------------------------------------------------
def runner_name(hours: float | None) -> str:
    return ZERO_SHOT if hours is None else f"whisper-small-lora-h{hours:g}"


def make_plan(hours: tuple[float, ...] = (1, 2, 5, 10), full_conditions_for: tuple[float | None, ...] = (10, None),
              all_conditions: bool = False) -> list[dict]:
    """Ordered work list: h10 first (the headline), then zero-shot, then the smaller adapters (clean only by default)."""
    order = [10] + [None] + sorted((h for h in hours if h != 10), reverse=True)
    items = []
    for h in order:
        if h is not None and h not in hours:
            continue
        full = all_conditions or h in full_conditions_for
        items.append({"runner": runner_name(h), "hours": h, "conditions": list(CONDITIONS) if full else ["clean16k"]})
    return items


def estimate_minutes(plan: list[dict], n_test: int = 500, n_dev: int = 300, train_cached: bool = False) -> tuple[float, dict]:
    parts = dict(ASSUMED_SETUP_MIN)
    if train_cached:
        parts["train_prep"] = 2
    dec = 0.0
    for it in plan:
        per = ASSUMED_S_PER_UTT["zeroshot" if it["hours"] is None else "adapter"]
        dec += (len(it["conditions"]) * n_test + n_dev) * per / 60.0
    parts["decode"] = round(dec, 1)
    return round(sum(parts.values()), 1), parts


# ---------------------------------------------------------------- leakage -----------------------------------------------
def _norm_raw(text: str) -> str:
    from bench.textnorm import normalise_raw

    return normalise_raw(text)


def _norm_canon(text: str) -> str:
    from bench.textnorm import normalise_canon

    return normalise_canon(text)


class TextIndex:
    """Inverted index over canonical tokens of a train text collection, for exact and near-duplicate lookup."""

    def __init__(self, texts: list[str], ids: list[str] | None = None):
        self._build([_norm_raw(t) for t in texts], [_norm_canon(t) for t in texts], ids or [str(i) for i in range(len(texts))])

    def _build(self, raw: list[str], canon: list[str], ids: list[str]) -> None:
        self.ids, self.raw_list, self.canon_list = ids, raw, canon
        self.raw, self.canon = set(raw), set(canon)
        self.toks = [c.split() for c in canon]
        self.post: dict[str, list[int]] = {}
        for i, tk in enumerate(self.toks):
            for t in set(tk):
                self.post.setdefault(t, []).append(i)
        self.cap = max(25, int(CONTEXT_FREQ_CAP * max(1, len(canon))))

    def excluding(self, drop_ids: set[str]) -> TextIndex:
        """Same collection without some ids (no re-normalisation): e.g. the pool without the dev utterances themselves."""
        keep = [i for i, x in enumerate(self.ids) if x not in drop_ids]
        new = object.__new__(TextIndex)
        new._build([self.raw_list[i] for i in keep], [self.canon_list[i] for i in keep], [self.ids[i] for i in keep])
        return new

    def lookup(self, text: str, threshold: float = NEAR_THRESHOLD) -> dict:
        """{exact_norm, exact_canon, near, best_ratio}: `near` = a train sentence with difflib ratio >= threshold."""
        raw, canon = _norm_raw(text), _norm_canon(text)
        res = {"exact_norm": raw in self.raw, "exact_canon": canon in self.canon, "near": False, "best_ratio": 0.0}
        if res["exact_canon"]:
            res["best_ratio"] = 1.0
            return res
        toks = canon.split()
        uniq = sorted(set(toks), key=lambda t: len(self.post.get(t, ())))
        use = [t for t in uniq if 0 < len(self.post.get(t, ())) <= self.cap] or [t for t in uniq[:3] if t in self.post]
        cnt: Counter = Counter()
        for t in use:
            cnt.update(self.post[t])
        need = max(1, math.ceil(0.5 * len(use)))
        for i, c in cnt.most_common(40):
            if c < need:
                break
            r = difflib.SequenceMatcher(None, toks, self.toks[i], autojunk=False).ratio()
            res["best_ratio"] = max(res["best_ratio"], r)
            if r >= threshold:
                res["near"] = True
        return res


def overlap_stats(eval_recs: list[dict], index: TextIndex) -> tuple[dict, set[str]]:
    """Counts and percentages for one eval set against one train index, plus the ids whose text counts as seen."""
    hits = {r["id"]: index.lookup(r["text"]) for r in eval_recs}
    n = len(eval_recs)
    seen = {i for i, h in hits.items() if h["exact_canon"] or h["near"]}
    out = {"n_eval": n,
           "exact_norm": sum(h["exact_norm"] for h in hits.values()),
           "exact_canon": sum(h["exact_canon"] for h in hits.values()),
           "near_not_exact": sum(h["near"] and not h["exact_canon"] for h in hits.values()),
           "seen": len(seen), "unseen": n - len(seen)}
    for k in ("exact_norm", "exact_canon", "near_not_exact", "seen"):
        out[f"pct_{k}"] = round(100.0 * out[k] / n, 2) if n else None
    return out, seen


def leakage_report(r1_test: list[dict], dev: list[dict], train_by_hours: dict[float, list[dict]],
                   pool: list[dict] | None = None, expect: dict | None = None) -> tuple[dict, set[str], set[str]]:
    """Build leakage.json. `pool` = every train-archive utterance ({id, text}), optional. The seen/unseen split used for scoring
    is test-vs-train_h10 (the largest set; for the smaller adapters it is a conservative superset because subsets are nested)."""
    from bench.results import now_utc

    big = max(train_by_hours)
    idx = {h: TextIndex([r["text"] for r in recs], [r["id"] for r in recs]) for h, recs in train_by_hours.items()}
    rep: dict = {
        "kind": "leakage", "experiment": EXPERIMENT, "schema_version": 1, "created_utc": now_utc(),
        "method": {"normalisation": "bench.textnorm.normalise_raw (exact_norm); normalise_canon, script-insensitive (exact_canon)",
                   "near_duplicate": f"difflib ratio >= {NEAR_THRESHOLD} on canonical tokens; candidates share >= half of the "
                                     "rarer tokens",
                   "seen_definition": "exact_canon or near duplicate in the h10 training text",
                   "scoring_subset": f"unseen = not seen vs train h{big:g}; conservative for the smaller adapters (nested subsets)"},
        "train": {f"h{h:g}": {"n_utts": len(r), "hours": round(sum(float(x["duration_s"]) for x in r) / 3600.0, 3)}
                  for h, r in sorted(train_by_hours.items())},
        "r1_test_vs_train": {}, "r2_dev_vs_train": {}, "expected_checks": expect or {},
    }
    seen_test: set[str] = set()
    seen_dev: set[str] = set()
    for h in sorted(train_by_hours):
        st, s_t = overlap_stats(r1_test, idx[h])
        sd, s_d = overlap_stats(dev, idx[h])
        rep["r1_test_vs_train"][f"h{h:g}"], rep["r2_dev_vs_train"][f"h{h:g}"] = st, sd
        if h == big:
            seen_test, seen_dev = s_t, s_d
    if pool:
        full = TextIndex([r["text"] for r in pool], [r["id"] for r in pool])
        rep["train"]["archive_all"] = {"n_utts": len(pool)}
        rep["r1_test_vs_train"]["archive_all"] = overlap_stats(r1_test, full)[0]
        rep["r2_dev_vs_train"]["archive_all"] = overlap_stats(dev, full.excluding({r["id"] for r in dev}))[0]
    rep["seen_ids"] = {"r1_test": sorted(seen_test), "r2_dev": sorted(seen_dev)}
    rep["seen_examples_r1_test"] = [{"id": r["id"], "text": r["text"], **idx[big].lookup(r["text"])}
                                    for r in r1_test if r["id"] in seen_test][:5]
    return rep, seen_test, seen_dev


# ---------------------------------------------------------------- scoring -----------------------------------------------
def subset_block(refs: list[str], raw_hyps: list[str]) -> dict | None:
    if not refs:
        return None
    from train.lora_whisper import score_hyps

    return score_hyps(refs, raw_hyps)


def split_blocks(records: list[dict], raw_hyps: list[str], seen_ids: set[str]) -> dict:
    un = [(r["text"], h) for r, h in zip(records, raw_hyps, strict=True) if r["id"] not in seen_ids]
    sn = [(r["text"], h) for r, h in zip(records, raw_hyps, strict=True) if r["id"] in seen_ids]
    return {"unseen_text": subset_block([a for a, _ in un], [b for _, b in un]),
            "seen_text": subset_block([a for a, _ in sn], [b for _, b in sn])}


def build_result(*, runner: str, model_id: str, condition: str, records: list[dict], raw_hyps: list[str], decode_seconds: float,
                 seen_ids: set[str], extra: dict | None = None) -> dict:
    """One result file in exactly the R1 schema (bench.results.new_bench_result) + `unseen_text` / `seen_text` blocks.

    Same scoring as bench.r1.score: loops collapsed, metrics.compute_all with empty entity lists, uncollapsed numbers kept.
    Latency is the batch decode wall time shared out by audio duration (a batched T4 decode, not comparable to R1 latencies).
    """
    from bench import metrics, textnorm
    from bench.results import new_bench_result

    refs = [r["text"] for r in records]
    hyps = [textnorm.collapse_repeats(h) for h in raw_hyps]
    ents = [r.get("entities") or [] for r in records]
    m = metrics.compute_all(refs, hyps, ents)
    n_loops = sum(1 for a, b in zip(raw_hyps, hyps, strict=True) if a.split() != b.split())
    secs = sum(float(r["duration_s"]) for r in records)
    lat = [decode_seconds * 1000.0 * float(r["duration_s"]) / secs for r in records] if secs else [0.0] * len(records)
    res_extra = {"n_empty_hyp": sum(1 for h in hyps if not h.strip()), "n_loop_collapsed": n_loops, "experiment": EXPERIMENT,
                 "latency_note": "batched Colab T4 decode, time shared out by audio duration; not comparable to R1 latencies",
                 "decode_seconds": round(decode_seconds, 1)}
    if n_loops:
        mu = metrics.compute_all(refs, raw_hyps, ents)
        res_extra["metrics_without_loop_collapse"] = {k: mu[k] for k in ("wer", "cer", "mer", "switch_point_error")}
    res_extra |= split_blocks(records, raw_hyps, seen_ids)
    res_extra |= extra or {}
    return new_bench_result(runner=runner, model_id=model_id, condition=condition, split="test", dataset=DATASET, metrics=m,
                            latencies_ms=lat, audio_seconds=secs, cost_usd=0.0, synthetic=False, extra=res_extra)


def check_reproduction(name: str, dev_mer: float, expected: float | None, tol: float = 0.015) -> str:
    if expected is None:
        return f"{name}: dev MER {100 * dev_mer:.1f}% (no reference to compare)"
    d = dev_mer - expected
    flag = "OK" if abs(d) <= tol else "MISMATCH (check adapter loading / decoding)"
    return f"{name}: dev MER {100 * dev_mer:.1f}% vs {100 * expected:.1f}% in sweep.json ({100 * d:+.1f} pt) {flag}"


# ---------------------------------------------------------------- data --------------------------------------------------
def digest(recs: list[dict]) -> str:
    return hashlib.sha1("\n".join(sorted(r["id"] for r in recs)).encode()).hexdigest()[:12]  # = train.lora_whisper.ids_digest


def build_test_subset(raw_root: str | Path, out_dir: str | Path, r1_ids_path: str | Path, workers: int = 4) -> list[dict]:
    """The R1 subset from the extracted OpenSLR test archive: data.mucs.choose with the R1 seed, ids asserted identical."""
    from data.audio import duration_s, run_ffmpeg
    from data.mucs import choose, read_kaldi
    from train.colab_prep import find_kaldi_root

    meta = json.loads(Path(r1_ids_path).read_text(encoding="utf-8"))
    root = find_kaldi_root(raw_root)
    wav_index = {p.stem: p for p in Path(raw_root).rglob("*.wav")}
    chosen = choose(read_kaldi(root), meta["n"], meta["seed"])
    if [r["id"] for r in chosen] != meta["ids"]:
        raise AssertionError("rebuilt R1 subset ids differ from data/manifests/mucs_r1_ids.json: wrong archive or seed")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def cut(r: dict) -> dict:
        dst = out / f"{r['id']}.wav"
        if not dst.exists():
            run_ffmpeg(["-ss", str(r["start"]), "-t", str(r["end"] - r["start"]), "-i", str(wav_index[r["recording"]]),
                        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])
        return {"id": r["id"], "speaker": r["speaker"], "audio": str(dst), "text": r["text"],
                "duration_s": round(duration_s(dst), 3), "source": "mucs2021_hi_en", "split": "test"}

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(cut, chosen))


def degrade_subset(records: list[dict], out_dir: str | Path, conditions: list[str], workers: int = 4, seed: int = 0) -> None:
    """R1's degradation (data.degrade.degrade_file, seed 0, from the clean 16 kHz cut), skipping files that exist."""
    from data import degrade

    jobs = [(r["audio"], c) for c in conditions if c != "clean16k" for r in records
            if not (Path(out_dir) / c / f"{Path(r['audio']).stem}.wav").exists()]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: degrade.degrade_file(j[0], out_dir, j[1], seed), jobs))
    print(f"degraded {len(jobs)} files ({', '.join(c for c in conditions if c != 'clean16k')})", flush=True)


def cond_records(records: list[dict], cond: str, degraded_dir: str | Path) -> list[dict]:
    if cond == "clean16k":
        return records
    return [{**r, "audio": str(Path(degraded_dir) / cond / f"{Path(r['audio']).stem}.wav")} for r in records]


def prepare_train_side(work: str | Path, r2_data: str | Path, r1_ids_path: str | Path, hours: tuple[float, ...], seed: int,
                       expect: dict | None) -> dict:
    """Train selection per sweep point, dev records (with audio), and (when the archive had to be read) the whole train pool.

    Reuses /content/r2_data/manifest.jsonl if the training session's disk is still there; otherwise downloads and extracts the
    train archive exactly like the training cell and re-runs the same selection, cutting only the 300 dev utterances.
    """
    from data.manifest import read_jsonl
    from data.mucs import read_kaldi
    from train import colab_prep
    from train.lora_whisper import select_hours

    work, r2_data = Path(work), Path(r2_data)
    pool = None
    if (r2_data / "manifest.jsonl").exists():
        print(f"reusing {r2_data}/manifest.jsonl (training session's data)", flush=True)
        rows = read_jsonl(r2_data / "manifest.jsonl")
        train = [r for r in rows if r["split"] == "train"]
        dev = [r for r in rows if r["split"] == "dev"]
        source = "r2_data"
    else:
        r1_ids = json.loads(Path(r1_ids_path).read_text(encoding="utf-8"))["ids"]
        raw = colab_prep.extract(colab_prep.download(colab_prep.URLS, work), work / "extracted")
        root = colab_prep.find_kaldi_root(raw)
        wav_index = {p.stem: p for p in root.rglob("*.wav")}
        recs = read_kaldi(root)
        for r in recs:
            r["duration_s"] = round(r["end"] - r["start"], 3)
            r["source"] = colab_prep.SOURCE
        recs = [r for r in recs if r["recording"] in wav_index]
        sel, stats = colab_prep.select_records(recs, r1_ids, max(hours), 300, seed)
        print("selection:", json.dumps(stats), flush=True)
        train = [r for r in sel if r["split"] == "train"]
        dev = [r for r in sel if r["split"] == "dev"]
        colab_prep.cut_audio(dev, wav_index, work / "dev16k")
        pool = [{"id": r["id"], "text": r["text"]} for r in recs]
        source = "rebuilt from the train archive"
    by_h = {float(h): select_hours(train, float(h), seed) for h in hours}
    if expect:
        if expect.get("dev_ids_sha1") and digest(dev) != expect["dev_ids_sha1"]:
            raise AssertionError(f"dev set differs from the one R2 was scored on ({digest(dev)} != {expect['dev_ids_sha1']})")
        for h, n in (expect.get("n_train_utts") or {}).items():
            if float(h) in by_h and len(by_h[float(h)]) != n:
                raise AssertionError(f"h{h}: reselected {len(by_h[float(h)])} training utterances, R2 trained on {n}")
        print("selection matches results/r2/sweep.json (dev id digest and training-set sizes)", flush=True)
    return {"train_by_hours": by_h, "dev": dev, "pool": pool, "source": source}


# ---------------------------------------------------------------- models and decoding -----------------------------------
def load_model(base_model: str, adapter_dir: str | Path | None = None):
    """Base Whisper, optionally with a saved PEFT adapter (not merged, so decoding is the one the dev scores were made with)."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from train.lora_whisper import DEFAULTS

    processor = WhisperProcessor.from_pretrained(base_model, language=DEFAULTS["language"], task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    if adapter_dir is not None:
        from peft import PeftModel

        model.config.forced_decoder_ids = None
        model.generation_config.language = DEFAULTS["language"]
        model.generation_config.task = "transcribe"
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()
    return model, processor


def _free(model) -> None:
    import gc

    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _hyp_path(hyp_dir: Path, runner: str, cond: str, split: str) -> Path:
    return hyp_dir / f"{runner}__{cond}__{split}.json"


def run_all(*, test_records: list[dict], dev_records: list[dict], seen_test: set[str], seen_dev: set[str], degraded_dir: str | Path,
            adapters_dir: str | Path, out_dir: str | Path, base_model: str, plan: list[dict], expect: dict | None = None,
            batch_size: int = 16, loader=None, log=print, extra_common: dict | None = None) -> dict:
    """Decode every (runner, condition) in `plan`, write result JSONs and dev_rescore.json. Resumable at (runner, condition).

    A plan item may carry its own `adapter` directory (R4 reuses this function); `extra_common` is merged into every result file
    (R4 sets its experiment tag and notes there)."""
    from bench.results import now_utc, write_result
    from train.lora_whisper import score_hyps, transcribe

    loader = loader or load_model
    out_dir = Path(out_dir)
    hyp_dir = out_dir / "hyps"
    hyp_dir.mkdir(parents=True, exist_ok=True)
    dev_path = out_dir / "dev_rescore.json"
    dev_rescore = json.loads(dev_path.read_text(encoding="utf-8")) if dev_path.exists() else {
        "kind": "r2_dev_rescore", "experiment": EXPERIMENT, "schema_version": 1, "dev_ids_sha1": digest(dev_records),
        "n_dev": len(dev_records), "models": {}}
    todo_total = sum(len(it["conditions"]) + (1 if dev_records else 0) for it in plan)
    done_n, t_start = 0, time.time()
    for it in plan:
        runner, h = it["runner"], it["hours"]
        adapter = Path(it["adapter"]) if it.get("adapter") else (None if h is None else Path(adapters_dir) / f"h{h:g}")
        jobs = [(c, "test") for c in it["conditions"]] + ([("clean16k", "dev")] if dev_records else [])
        if adapter is not None and not (adapter / "adapter_config.json").exists():
            log(f"!! {runner}: no adapter at {adapter}; skipping this runner")
            done_n += len(jobs)
            continue
        model = processor = None
        for cond, split in jobs:
            hp = _hyp_path(hyp_dir, runner, cond, split)
            recs = dev_records if split == "dev" else cond_records(test_records, cond, degraded_dir)
            if hp.exists():
                cached = json.loads(hp.read_text(encoding="utf-8"))
            else:
                if model is None:
                    log(f"[{runner}] loading model" + (f" + adapter {adapter}" if adapter else ""))
                    model, processor = loader(base_model, adapter)
                t0 = time.time()
                hyps = transcribe(model, processor, recs, batch_size)
                cached = {"decode_seconds": time.time() - t0, "hyps": {r["id"]: h_ for r, h_ in zip(recs, hyps, strict=True)}}
                hp.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
                log(f"[{runner} {cond} {split}] decoded {len(recs)} utts in {cached['decode_seconds']:.0f}s "
                    f"({cached['decode_seconds'] / max(1, len(recs)):.2f} s/utt)")
            raw = [cached["hyps"][r["id"]] for r in recs]
            if split == "dev":
                key = "zeroshot" if h is None else f"{h:g}"
                exp_mer = ((expect or {}).get("dev_mer") or {}).get(key)
                full = score_hyps([r["text"] for r in recs], raw)
                dev_rescore["models"][runner] = {"full": full, **split_blocks(recs, raw, seen_dev),
                                                 "sweep_json_dev_mer": exp_mer}
                log("  " + check_reproduction(runner, full["mer"], exp_mer))
                dev_rescore["created_utc"] = now_utc()
                dev_path.write_text(json.dumps(dev_rescore, indent=2, ensure_ascii=False), encoding="utf-8")
            else:
                rp = out_dir / f"{runner}__{cond}__test.json"
                if not rp.exists():
                    extra = {"base_model": base_model, "decoding": "greedy (num_beams=1, no temperature fallback), language=hi, "
                             "repetition loops collapsed (as R1); HF transformers, fp32 weights + fp16 autocast",
                             "leakage": "leakage.json"}
                    if h is not None:
                        extra["adapter"] = {"hours_requested": h, "path": f"h{h:g}"}
                    elif adapter is not None:
                        extra["adapter"] = {"path": str(adapter)}
                    tag = "" if adapter is None else f"+lora-h{h:g}" if h is not None else f"+lora-{runner.rsplit('-', 1)[-1]}"
                    mid = f"{base_model}{tag}/hf-transformers/greedy"
                    extra |= extra_common or {}
                    res = build_result(runner=runner, model_id=mid, condition=cond, records=recs, raw_hyps=raw,
                                       decode_seconds=cached["decode_seconds"], seen_ids=seen_test, extra=extra)
                    write_result(rp, res)
                    m, u = res["metrics"], res["unseen_text"]
                    log(f"  {runner:24s} {cond:10s} WER {m['wer']:.3f} MER {m['mer']:.3f} switch {m['switch_point_error']:.3f}"
                        + (f" | unseen-text MER {u['mer']:.3f} (n={u['n_utterances']})" if u else ""))
            done_n += 1
        if model is not None:
            _free(model)
        el = (time.time() - t_start) / 60
        log(f"-- {done_n}/{todo_total} jobs done, {el:.1f} min elapsed")
    return dev_rescore


# ---------------------------------------------------------------- output -----------------------------------------------
def make_zip(eval_dir: str | Path, zip_path: str | Path) -> Path:
    eval_dir, zip_path = Path(eval_dir), Path(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(eval_dir.rglob("*")):
            if p.is_file():
                z.write(p, Path("r2_eval") / p.relative_to(eval_dir))
    return zip_path


def summary_table(out_dir: str | Path) -> str:
    rows = []
    for p in sorted(Path(out_dir).glob("*__test.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        u = r.get("unseen_text") or {}
        rows.append(f"{r['runner']:24s} {r['condition']:10s} MER {100 * r['metrics']['mer']:5.1f}  WER {100 * r['metrics']['wer']:5.1f}"
                    f"  unseen-text MER {('%5.1f' % (100 * u['mer'])) if u else '  n/a'} (n={u.get('n_utterances', 0)})")
    return "\n".join(rows)


def colab_main(*, out: str = "/content/drive/MyDrive/bolobench_r2", work: str = "/content/eval_work",
               r2_data: str = "/content/r2_data", repo: str = "/content/bolobench", base_model: str = "openai/whisper-small",
               expect: dict | None = None, hours: tuple[float, ...] = (1, 2, 5, 10), all_conditions: bool = False,
               seed: int = 20261206) -> Path:
    """The whole job (steps 2 to 6 of the cell). Returns the zip path."""
    from train import colab_prep

    assert shutil.which("ffmpeg"), "ffmpeg missing (apt-get install -y ffmpeg)"
    seed = (expect or {}).get("seed", seed)
    out_dir = Path(out) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_p = Path(work)
    r1_ids = Path(repo) / "data" / "manifests" / "mucs_r1_ids.json"
    plan = make_plan(tuple(hours), all_conditions=all_conditions)
    tot, parts = estimate_minutes(plan, train_cached=(Path(r2_data) / "manifest.jsonl").exists())
    print(f"Estimated time on a T4: about {tot:.0f} min ({', '.join(f'{k} {v:g}' for k, v in parts.items())}). Assumed decode "
          f"speeds, measured values are printed as it goes. Resumable.", flush=True)
    t0 = time.time()

    def step(msg: str) -> None:
        print(f"\n=== {msg} ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)

    step("1/5 R1 test subset (OpenSLR test archive)")
    test_urls = [u.replace(colab_prep.ARCHIVE, TEST_ARCHIVE) for u in colab_prep.URLS]
    arch = colab_prep.download(test_urls, work_p / "test_dl", TEST_EXPECTED_BYTES, TEST_ARCHIVE)
    raw = colab_prep.extract(arch, work_p / "test_dl" / "extracted")
    test_records = build_test_subset(raw, work_p / "test16k", r1_ids)
    print(f"R1 subset rebuilt: {len(test_records)} utterances, ids identical to mucs_r1_ids.json", flush=True)

    step("2/5 R1 degradation conditions")
    degraded = work_p / "degraded"
    degrade_subset(test_records, degraded, sorted({c for it in plan for c in it["conditions"]}))

    step("3/5 train/dev selection and leakage check")
    leak_path = out_dir / "leakage.json"
    dev_pending = any(not _hyp_path(out_dir / "hyps", it["runner"], "clean16k", "dev").exists() for it in plan)
    if leak_path.exists() and not dev_pending:
        leak = json.loads(leak_path.read_text(encoding="utf-8"))
        dev_records = []
        print("leakage.json already there, reusing it", flush=True)
    else:
        prep = prepare_train_side(work_p / "train_dl", r2_data, r1_ids, tuple(hours), seed, expect)
        dev_records = prep["dev"]
        if leak_path.exists():
            leak = json.loads(leak_path.read_text(encoding="utf-8"))
        else:
            leak, _, _ = leakage_report(test_records, dev_records, prep["train_by_hours"], prep["pool"], expect)
            leak["train_source"] = prep["source"]
            leak_path.write_text(json.dumps(leak, indent=2, ensure_ascii=False), encoding="utf-8")
    seen_test, seen_dev = set(leak["seen_ids"]["r1_test"]), set(leak["seen_ids"]["r2_dev"])
    big = f"h{max(hours):g}"
    t, d = leak["r1_test_vs_train"][big], leak["r2_dev_vs_train"][big]
    print(f"LEAKAGE vs the {big} training text: R1 test {t['pct_exact_canon']}% exact (normalised), {t['pct_seen']}% exact or near "
          f"({t['unseen']} unseen of {t['n_eval']}); R2 dev {d['pct_exact_canon']}% exact, {d['pct_seen']}% exact or near "
          f"({d['unseen']} unseen of {d['n_eval']})", flush=True)

    step("4/5 decoding (zero-shot and adapters)")
    run_all(test_records=test_records, dev_records=dev_records, seen_test=seen_test, seen_dev=seen_dev, degraded_dir=degraded,
            adapters_dir=out, out_dir=out_dir, base_model=base_model, plan=plan, expect=expect)

    step("5/5 summary and zip")
    print(summary_table(out_dir))
    zp = make_zip(out_dir, "/content/bolobench_r2_eval.zip")
    shutil.copy(zp, out_dir / zp.name)
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min -> {zp} (also in Drive: {out_dir / zp.name})")
    return zp
