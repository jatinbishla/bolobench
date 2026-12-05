"""LoRA fine-tune of Whisper-small on Hinglish. One script, two homes: the Colab notebook (free T4, fp16) and the
Vertex custom-job twin (train/vertex_job.py runs this same module in a container).

    python -m train.lora_whisper --manifest data/manifests/manifest.jsonl --hours 20 --output adapters/run1
    python -m train.lora_whisper --manifest ... --sweep 1 2 5 10 20 --output adapters/sweep   # R2 data-size sweep

Status: written against the Hugging Face Transformers / PEFT docs but NOT run in the offline build step (no GPU, no
data). The pure helpers (subset selection, config) are unit-tested; the training loop first runs in Colab.

Design notes
  - Base model: openai/whisper-small (config models.finetuned.base_model). fp16 mixed precision for the T4.
  - LoRA on attention q_proj and v_proj (r=32, alpha=64, dropout 0.05): ~1-2 percent of parameters, adapter < 100 MB.
  - Training text is the RAW reference (script as written). Scoring normalisation lives in bench/, not here.
  - The held-out split is never read; only `--train-split` and `--eval-split` records are used.
  - R2: --sweep trains one adapter per hours value on nested subsets (each subset contains the smaller one) and writes
    results/<out>/sweep.json with the dev WER/MER per size. Numbers exist only after a real run.
"""

from __future__ import annotations

import argparse
import json
import random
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
}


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
    return [r for r in rows if r["split"] == split]


def train(manifest: str, hours: float, output: str, base_model: str = DEFAULTS["base_model"], epochs: int = DEFAULTS["epochs"],
          seed: int = 0, train_split: str = "train", eval_split: str = "dev", max_eval: int = 500) -> dict:
    """Train one adapter. Heavy imports are local so the module imports (and the helpers test) without torch."""
    import numpy as np
    import soundfile as sf
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

    from bench import metrics

    train_recs = select_hours(load_split(manifest, train_split), hours, seed)
    eval_recs = load_split(manifest, eval_split)[:max_eval]
    if not train_recs:
        raise SystemExit("no training records selected")
    print(f"training on {len(train_recs)} utterances = {total_hours(train_recs):.2f} h; eval {len(eval_recs)} utts")

    processor = WhisperProcessor.from_pretrained(base_model, language=DEFAULTS["language"], task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    model.config.forced_decoder_ids = None
    model.generation_config.language = DEFAULTS["language"]
    model.generation_config.task = "transcribe"
    model = get_peft_model(model, LoraConfig(**lora_config_kwargs()))
    model.print_trainable_parameters()

    def featurize(rec: dict) -> dict:
        audio, sr = sf.read(rec["audio"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        feats = processor.feature_extractor(audio, sampling_rate=sr).input_features[0]
        labels = processor.tokenizer(rec["text"]).input_ids[: DEFAULTS["max_label_len"]]
        return {"input_features": feats, "labels": labels}

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, recs):
            self.recs = recs

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, i):
            return featurize(self.recs[i])

    def collate(batch):
        inputs = processor.feature_extractor.pad([{"input_features": b["input_features"]} for b in batch], return_tensors="pt")
        labels = processor.tokenizer.pad([{"input_ids": b["labels"]} for b in batch], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == model.config.decoder_start_token_id).all():
            ids = ids[:, 1:]
        inputs["labels"] = ids
        return inputs

    args = Seq2SeqTrainingArguments(
        output_dir=output, per_device_train_batch_size=DEFAULTS["per_device_batch"],
        gradient_accumulation_steps=DEFAULTS["grad_accum"], learning_rate=DEFAULTS["learning_rate"],
        warmup_steps=DEFAULTS["warmup_steps"], num_train_epochs=epochs, fp16=torch.cuda.is_available(),
        logging_steps=25, save_strategy="no", report_to="none", remove_unused_columns=False,
        label_names=["labels"], seed=seed, dataloader_num_workers=2)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=Dataset(train_recs), data_collator=collate)
    trainer.train()
    model.save_pretrained(output)
    processor.save_pretrained(output)

    model.eval()
    hyps = []
    for rec in eval_recs:
        feats = torch.tensor(featurize(rec)["input_features"]).unsqueeze(0).to(model.device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=torch.cuda.is_available()):
            ids = model.generate(input_features=feats, max_new_tokens=225)
        hyps.append(processor.batch_decode(ids, skip_special_tokens=True)[0])
    refs = [r["text"] for r in eval_recs]
    summary = {
        "kind": "train_run", "hours_requested": hours, "hours_used": total_hours(train_recs),
        "n_train_utts": len(train_recs), "epochs": epochs, "seed": seed, "base_model": base_model,
        "eval_split": eval_split, "n_eval_utts": len(eval_recs),
        "dev_wer": metrics.wer(refs, hyps) if refs else None, "dev_mer": metrics.mer(refs, hyps) if refs else None,
        "dev_switch_point_error": metrics.switch_point_error(refs, hyps)["rate"] if refs else None,
        "lora": lora_config_kwargs(), "mean_hyp_len": float(np.mean([len(h.split()) for h in hyps])) if hyps else 0.0,
    }
    Path(output, "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hours", type=float, default=20.0)
    ap.add_argument("--sweep", type=float, nargs="*", default=None, help="hours values for the R2 data-size sweep")
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-model", default=DEFAULTS["base_model"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.sweep:
        points = []
        for h in a.sweep:
            s = train(a.manifest, h, str(Path(a.output) / f"h{h:g}"), a.base_model, a.epochs, a.seed)
            points.append({"hours": s["hours_used"], "wer": s["dev_wer"], "mer": s["dev_mer"],
                           "switch_point_error": s["dev_switch_point_error"]})
        out = Path(a.output) / "sweep.json"
        out.write_text(json.dumps({"kind": "sweep", "experiment": "R2", "split": "dev", "points": points}, indent=2))
        print(f"wrote {out}")
    else:
        train(a.manifest, a.hours, a.output, a.base_model, a.epochs, a.seed)


if __name__ == "__main__":
    main()
