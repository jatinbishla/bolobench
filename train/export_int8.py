"""Merge a LoRA adapter into Whisper and export a CTranslate2 model for faster-whisper (int8 by default).

    python -m train.export_int8 --adapter adapters/run1 --output models/hinglish-int8            # prints the plan
    python -m train.export_int8 --adapter adapters/run1 --output models/hinglish-int8 --execute
    python -m train.export_int8 --adapter adapters/run1 --output models/hinglish-fp16 --quantization float16 --execute

R3 compares --quantization int8 / int8_float16 / float16 for accuracy against latency and memory.
Steps: PeftModel.from_pretrained -> merge_and_unload -> save_pretrained (HF checkpoint) -> ct2-transformers-converter.
The converter needs a saved Transformers checkpoint directory, so the merged model is written to disk first.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

QUANTIZATIONS = ("int8", "int8_float16", "int8_float32", "float16", "float32")


def build_convert_cmd(merged_dir: str, output_dir: str, quantization: str = "int8") -> list[str]:
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"quantization must be one of {QUANTIZATIONS}")
    return ["ct2-transformers-converter", "--model", merged_dir, "--output_dir", output_dir,
            "--copy_files", "tokenizer.json", "preprocessor_config.json", "--quantization", quantization, "--force"]


def merge_adapter(adapter_dir: str, base_model: str, merged_dir: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperProcessor

    base = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(merged_dir)
    WhisperProcessor.from_pretrained(base_model).save_pretrained(merged_dir)
    # newer transformers writes processor_config.json only; the CTranslate2 converter and faster-whisper need this file
    WhisperFeatureExtractor.from_pretrained(base_model).save_pretrained(merged_dir)


def export(adapter_dir: str, output_dir: str, base_model: str, quantization: str = "int8", execute: bool = False) -> list[str]:
    merged = str(Path(output_dir).with_name(Path(output_dir).name + "-merged-hf"))
    cmd = build_convert_cmd(merged, output_dir, quantization)
    print(f"1. merge adapter {adapter_dir} into {base_model} -> {merged}")
    print("2. " + " ".join(shlex.quote(c) for c in cmd))
    if execute:
        merge_adapter(adapter_dir, base_model, merged)
        subprocess.run(cmd, check=True)
    else:
        print("dry run: pass --execute to run")
    return cmd


def main() -> None:
    from common.config import get, load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--quantization", default="int8", choices=QUANTIZATIONS)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    base = a.base_model or get(load_config(a.config), "models.finetuned.base_model")
    export(a.adapter, a.output, base, a.quantization, a.execute)


if __name__ == "__main__":
    main()
