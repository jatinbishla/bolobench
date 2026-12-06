"""LoRA fine-tune of Whisper-small on Hinglish. One script, two homes: the Colab notebook (free T4, fp16) and the
Vertex custom-job twin (train/vertex_job.py runs this same module in a container).

    python -m train.lora_whisper --manifest data/manifests/manifest.jsonl --hours 20 --output adapters/run1
    python -m train.lora_whisper --manifest ... --sweep 1 2 5 10 --output adapters/sweep   # R2 data-size sweep

Status: the helpers are unit-tested and the whole loop (data prep, 2 training steps, dev scoring, resume) was dry-run on
CPU with a tiny model and synthetic audio; the real T4 run happens in Colab (train/notebooks).

Design notes
  - Base model: openai/whisper-small (config models.finetuned.base_model). fp16 mixed precision for the T4.
  - LoRA on attention q_proj and v_proj (r=32, alpha=64, dropout 0.05): ~1-2 percent of parameters, adapter < 100 MB.
  - Training text is the RAW reference (script as written). Scoring normalisation lives in bench/, not here.
  - The held-out split is never read; only `--train-split` and `--eval-split` records are used.
  - R2: --sweep trains one adapter per hours value on nested subsets (each subset contains the smaller one) and writes
    <out>/sweep.json with the dev WER/MER per size plus the zero-shot baseline on the same dev set. Resumable: a point
    whose <out>/h<hours>/train_summary.json exists is skipped, so a Colab disconnect only loses the point in progress.
  - Fit for a free T4 (15 GB): fp16, gradient checkpointing, batch 16 x accum 2, min_steps so tiny subsets still get
    enough updates. Dev decoding mirrors R1 (docs/metrics.md): greedy, no temperature fallback, language forced to Hindi,
    repetition loops collapsed with bench.textnorm.collapse_repeats before scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

DEFAULTS = {
    "base_model": "openai/whisper-small",
    "language": "hindi",
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "learning_rate": 1e-3,
    "per_device_batch": 16,
    "grad_accum": 2,
    "epochs": 3,
    "warmup_steps": 50,
    "max_label_len": 448,
    "min_steps": 120,  # optimizer-step floor, so a 1 h subset is not under-trained at 3 epochs
    "eval_batch": 16,
    "max_new_tokens": 225,
}
# Assumed T4 training throughput (utterances/s) with fp16 + gradient checkpointing. Only used to PRINT an estimate before
# each point; the measured value is printed afterwards and stored in train_summary.json.
ASSUMED_T4_UTT_PER_S = 3.0


def lora_config_kwargs(r: int = DEFAULTS["lora_r"], alpha: int = DEFAULTS["lora_alpha"],
                       dropout: float = DEFAULTS["lora_dropout"]) -> dict:
    return {"r": r, "lora_alpha": alpha, "lora_dropout": dropout, "target_modules": list(DEFAULTS["target_modules"]),
            "bias": "none"}


def select_hours(records: list[dict], hours: float, seed: int = 0) -> list[dict]:
    """Deterministic shuffled prefix of `records` whose total duration is >= `hours` (or all of them).

    Because the shuffle depends only on `seed`, the subset for 5 h is a prefix of the subset for 10 h (nested), which is
    what a data-size sweep needs.
    """
    order = sorted(records, key=lambda r: r["id"])
    random.Random(seed).shuffle(order)
    out, total = [], 0.0
    for r in order:
        if total >= hours * 3600.0:
            break
        out.append(r)
        total += float(r["duration_s"])
    return out


def total_hours(records: list[dict]) -> float:
    return sum(float(r["duration_s"]) for r in records) / 3600.0


def load_split(manifest: str, split: str) -> list[dict]:
    with open(manifest, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if split == "heldout":
        raise ValueError("the held-out split must never be used for training or model selection")
    return [r for r in rows if r["split"] == split and r.get("source") != "heldout"]


def plan_steps(n_utts: int, epochs: int, per_device_batch: int, grad_accum: int, min_steps: int) -> tuple[int, int]:
    """(epochs actually used, optimizer steps): raise the epoch count until the run has at least `min_steps` steps."""
    steps_per_epoch = max(1, math.ceil(n_utts / (per_device_batch * grad_accum)))
    ep = max(epochs, math.ceil(min_steps / steps_per_epoch))
    return ep, ep * steps_per_epoch


def estimate_minutes(n_utts: int, epochs_used: int) -> float:
    return n_utts * epochs_used / ASSUMED_T4_UTT_PER_S / 60.0


def ids_digest(recs: list[dict]) -> str:
    return hashlib.sha1("\n".join(sorted(r["id"] for r in recs)).encode()).hexdigest()[:12]


def score_hyps(refs: list[str], raw_hyps: list[str]) -> dict:
    """Dev scoring identical to R1: collapse decoder repetition loops, then bench.metrics; keeps the uncollapsed numbers."""
    from bench import metrics, textnorm

    hyps = [textnorm.collapse_repeats(h) for h in raw_hyps]
    n_loops = sum(1 for a, b in zip(raw_hyps, hyps, strict=True) if a.split() != b.split())
    m = metrics.compute_all(refs, hyps)
    out = {"wer": m["wer"], "cer": m["cer"], "mer": m["mer"], "switch_point_error": m["switch_point_error"],
           "n_utterances": len(refs), "n_loop_collapsed": n_loops, "n_empty_hyp": sum(1 for h in hyps if not h.strip())}
    if n_loops:
        mu = metrics.compute_all(refs, raw_hyps)
        out["metrics_without_loop_collapse"] = {k: mu[k] for k in ("wer", "cer", "mer", "switch_point_error")}
    return out


def _featurize(processor, rec: dict, with_labels: bool = True, augment=None) -> dict:
    import soundfile as sf

    audio, sr = sf.read(rec["audio"], dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:  # telephony conditions are 8 kHz WAVs; Whisper needs 16 kHz (faster-whisper resamples the same way in R1)
        import librosa

        audio, sr = librosa.resample(audio, orig_sr=sr, target_sr=16000), 16000
    if augment is not None:  # R4: on-the-fly telephony / noise augmentation of the 16 kHz waveform (training only)
        audio = augment(audio, rec)
    out = {"input_features": processor.feature_extractor(audio, sampling_rate=sr).input_features[0]}
    if with_labels:
        out["labels"] = processor.tokenizer(rec["text"]).input_ids[: DEFAULTS["max_label_len"]]
    return out


def transcribe(model, processor, recs: list[dict], batch_size: int = DEFAULTS["eval_batch"]) -> list[str]:
    """Greedy decode (R1 setting: num_beams=1, no sampling or temperature fallback, language forced to Hindi)."""
    import numpy as np
    import torch

    model.eval()
    order = sorted(range(len(recs)), key=lambda i: float(recs[i]["duration_s"]))
    hyps = [""] * len(recs)
    cuda = torch.cuda.is_available()
    dev = next(model.parameters()).device
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        feats = torch.tensor(np.stack([_featurize(processor, recs[i], False)["input_features"] for i in idx])).to(dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
            ids = model.generate(input_features=feats, language="hi", task="transcribe", num_beams=1, do_sample=False,
                                 max_new_tokens=DEFAULTS["max_new_tokens"])
        for i, h in zip(idx, processor.batch_decode(ids, skip_special_tokens=True), strict=True):
            hyps[i] = h.strip()
    return hyps


def baseline(manifest: str, output: str, base_model: str = DEFAULTS["base_model"], eval_split: str = "dev",
             max_eval: int = 500) -> dict:
    """Zero-shot base model on the same dev set with the same decoding. Resumable: reuses output/baseline.json."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    path = Path(output) / "baseline.json"
    eval_recs = load_split(manifest, eval_split)[:max_eval]
    if path.exists():
        b = json.loads(path.read_text(encoding="utf-8"))
        if b.get("dev_ids_sha1") == ids_digest(eval_recs):
            print(f"baseline: reusing {path}")
            return b
    t0 = time.time()
    processor = WhisperProcessor.from_pretrained(base_model, language=DEFAULTS["language"], task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    if torch.cuda.is_available():
        model.to("cuda")
    hyps = transcribe(model, processor, eval_recs)
    b = {"kind": "baseline", "model": base_model, "dev_ids_sha1": ids_digest(eval_recs),
         "eval_seconds": round(time.time() - t0, 1),
         "decoding": "greedy (num_beams=1, no temperature fallback), language=hi, repetition loops collapsed (as R1)",
         **score_hyps([r["text"] for r in eval_recs], hyps)}
    Path(output).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(b, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"baseline zero-shot {base_model}: WER {b['wer']:.3f} MER {b['mer']:.3f} switch {b['switch_point_error']:.3f} "
          f"({b['n_loop_collapsed']} loops collapsed)", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return b


def train(manifest: str, hours: float, output: str, base_model: str = DEFAULTS["base_model"], epochs: int = DEFAULTS["epochs"],
          seed: int = 0, train_split: str = "train", eval_split: str = "dev", max_eval: int = 500,
          min_steps: int = DEFAULTS["min_steps"], per_device_batch: int = DEFAULTS["per_device_batch"],
          grad_accum: int = DEFAULTS["grad_accum"], grad_checkpointing: bool = True, max_steps: int = -1,
          train_recs: list[dict] | None = None, eval_recs: list[dict] | None = None, augment=None, save_steps: int = 0) -> dict:
    """Train one adapter and score it on the dev set. Heavy imports are local so the module imports without torch.

    R4 hooks (defaults keep R2 behaviour): `train_recs` / `eval_recs` replace the manifest split (an empty `eval_recs` skips the
    dev scoring), `augment(audio16k, rec) -> audio16k` is applied to training audio only, and `save_steps > 0` writes a
    resumable checkpoint into `output` every that many steps (a re-run continues from the last one)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

    if train_recs is None:
        train_recs = select_hours(load_split(manifest, train_split), hours, seed)
    if eval_recs is None:
        eval_recs = load_split(manifest, eval_split)[:max_eval]
    if not train_recs:
        raise SystemExit("no training records selected")
    ep, steps = plan_steps(len(train_recs), epochs, per_device_batch, grad_accum, min_steps)
    print(f"training on {len(train_recs)} utterances = {total_hours(train_recs):.2f} h; eval {len(eval_recs)} utts; "
          f"{ep} epochs = {steps} steps; estimated {estimate_minutes(len(train_recs), ep):.0f} min on a T4 "
          f"(assumes {ASSUMED_T4_UTT_PER_S:g} utt/s)", flush=True)

    processor = WhisperProcessor.from_pretrained(base_model, language=DEFAULTS["language"], task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    model.config.forced_decoder_ids = None
    model.generation_config.language = DEFAULTS["language"]
    model.generation_config.task = "transcribe"
    if grad_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(**lora_config_kwargs()))
    model.print_trainable_parameters()

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, recs):
            self.recs = recs

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, i):
            return _featurize(processor, self.recs[i], True, augment)

    def collate(batch):
        inputs = processor.feature_extractor.pad([{"input_features": b["input_features"]} for b in batch], return_tensors="pt")
        labels = processor.tokenizer.pad([{"input_ids": b["labels"]} for b in batch], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == model.config.decoder_start_token_id).all():
            ids = ids[:, 1:]
        inputs["labels"] = ids
        return inputs

    cuda = torch.cuda.is_available()
    args = Seq2SeqTrainingArguments(
        output_dir=output, per_device_train_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum, learning_rate=DEFAULTS["learning_rate"],
        warmup_steps=min(DEFAULTS["warmup_steps"], max(1, steps // 10)), num_train_epochs=ep, max_steps=max_steps,
        fp16=cuda, gradient_checkpointing=grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if grad_checkpointing else None,
        logging_steps=25, save_strategy="steps" if save_steps else "no", save_steps=save_steps or 500, save_total_limit=1,
        report_to="none", remove_unused_columns=False,
        label_names=["labels"], seed=seed, dataloader_num_workers=2 if cuda else 0)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=Dataset(train_recs), data_collator=collate)
    t0 = time.time()
    resume = None
    if save_steps:
        from transformers.trainer_utils import get_last_checkpoint

        resume = get_last_checkpoint(output) if Path(output).is_dir() else None
        if resume:
            print(f"resuming from {resume}", flush=True)
    result = trainer.train(resume_from_checkpoint=resume)
    train_s = time.time() - t0
    seen = len(train_recs) * ep if max_steps < 0 else max_steps * per_device_batch * grad_accum
    print(f"trained in {train_s / 60:.1f} min ({seen / max(train_s, 1e-9):.2f} utt/s measured)", flush=True)
    Path(output).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    processor.save_pretrained(output)

    t1 = time.time()
    if eval_recs:
        hyps = transcribe(model, processor, eval_recs)
        sc = score_hyps([r["text"] for r in eval_recs], hyps)
    else:
        sc = {"wer": None, "cer": None, "mer": None, "switch_point_error": None, "n_loop_collapsed": 0}
    summary = {
        "kind": "train_run", "hours_requested": hours, "hours_used": total_hours(train_recs),
        "n_train_utts": len(train_recs), "epochs": ep, "steps": int(result.global_step), "seed": seed,
        "base_model": base_model, "eval_split": eval_split, "n_eval_utts": len(eval_recs),
        "dev_ids_sha1": ids_digest(eval_recs), "dev_wer": sc["wer"], "dev_cer": sc["cer"], "dev_mer": sc["mer"],
        "dev_switch_point_error": sc["switch_point_error"], "n_loop_collapsed": sc["n_loop_collapsed"],
        "metrics_without_loop_collapse": sc.get("metrics_without_loop_collapse"),
        "train_seconds": round(train_s, 1), "eval_seconds": round(time.time() - t1, 1),
        "measured_utt_per_s": round(seen / max(train_s, 1e-9), 3), "per_device_batch": per_device_batch,
        "grad_accum": grad_accum, "grad_checkpointing": grad_checkpointing, "lora": lora_config_kwargs(),
        "augmented": augment is not None,
    }
    Path(output, "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    model = trainer = None  # free GPU memory before the next sweep point
    if cuda:
        torch.cuda.empty_cache()
    return summary


def sweep_point(s: dict) -> dict:
    return {"hours": s["hours_used"], "hours_requested": s["hours_requested"], "wer": s["dev_wer"], "cer": s["dev_cer"],
            "mer": s["dev_mer"], "switch_point_error": s["dev_switch_point_error"], "n_train_utts": s["n_train_utts"],
            "epochs": s["epochs"], "steps": s["steps"], "n_loop_collapsed": s["n_loop_collapsed"],
            "train_minutes": round(s["train_seconds"] / 60.0, 1)}


def run_sweep(manifest: str, hours_list: list[float], output: str, base_model: str = DEFAULTS["base_model"],
              epochs: int = DEFAULTS["epochs"], seed: int = 0, max_eval: int = 500, **train_kw) -> dict:
    """Baseline + one adapter per hours value, resumable; sweep.json is rewritten after every point."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    digest = ids_digest(load_split(manifest, "dev")[:max_eval])
    base = baseline(manifest, output, base_model, max_eval=max_eval)
    points: list[dict] = []
    t_all = time.time()
    payload: dict = {}
    for i, h in enumerate(hours_list):
        d = out / f"h{h:g}"
        done = d / "train_summary.json"
        if done.exists():
            s = json.loads(done.read_text(encoding="utf-8"))
            if s.get("dev_ids_sha1") != digest:
                raise SystemExit(f"{done} was scored on a different dev set; delete {d} to retrain this point")
            print(f"[{i + 1}/{len(hours_list)}] {h:g} h: already done (dev WER {s['dev_wer']:.3f}), skipping", flush=True)
        else:
            print(f"[{i + 1}/{len(hours_list)}] {h:g} h: starting", flush=True)
            s = train(manifest, h, str(d), base_model, epochs, seed, max_eval=max_eval, **train_kw)
            print(f"  -> dev WER {s['dev_wer']:.3f} MER {s['dev_mer']:.3f} switch {s['dev_switch_point_error']:.3f}", flush=True)
        points.append(sweep_point(s))
        payload = {"kind": "sweep", "experiment": "R2", "split": "dev", "base_model": base_model, "seed": seed,
                   "dev_set": {"n_utterances": base["n_utterances"], "ids_sha1": digest,
                               "source": "MUCS 2021 Hindi-English TRAIN archive, dev speakers, never trained on"},
                   "decoding": base["decoding"], "baseline": {k: v for k, v in base.items() if k != "kind"},
                   "points": sorted(points, key=lambda p: p["hours"]), "complete": len(points) == len(hours_list)}
        (out / "sweep.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"sweep done in {(time.time() - t_all) / 60:.1f} min -> {out / 'sweep.json'}")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hours", type=float, default=20.0)
    ap.add_argument("--sweep", type=float, nargs="*", default=None, help="hours values for the R2 data-size sweep")
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-model", default=DEFAULTS["base_model"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-steps", type=int, default=DEFAULTS["min_steps"])
    ap.add_argument("--batch", type=int, default=DEFAULTS["per_device_batch"])
    ap.add_argument("--grad-accum", type=int, default=DEFAULTS["grad_accum"])
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests only: cap optimizer steps")
    ap.add_argument("--max-eval", type=int, default=500)
    a = ap.parse_args(argv)
    kw = {"min_steps": a.min_steps, "per_device_batch": a.batch, "grad_accum": a.grad_accum,
          "grad_checkpointing": not a.no_grad_checkpointing, "max_steps": a.max_steps}
    if a.sweep:
        run_sweep(a.manifest, a.sweep, a.output, a.base_model, a.epochs, a.seed, a.max_eval, **kw)
    else:
        train(a.manifest, a.hours, a.output, a.base_model, a.epochs, a.seed, max_eval=a.max_eval, **kw)


if __name__ == "__main__":
    main()
