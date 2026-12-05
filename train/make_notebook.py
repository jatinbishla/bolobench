"""Generate train/notebooks/whisper_small_lora_colab.ipynb from train/lora_whisper.py so there is one source of truth.

    python -m train.make_notebook          # rewrites the notebook; tests fail if it is out of date
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "notebooks" / "whisper_small_lora_colab.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def build() -> dict:
    train_src = (ROOT / "lora_whisper.py").read_text(encoding="utf-8")
    bench_pkg = ["metrics.py", "textnorm.py", "langtag.py", "lexicon.py"]
    cells = [
        _md("""
# BoloBench: Whisper-small LoRA on Hinglish (Colab, free T4)

Runtime: **GPU (T4)**. This notebook is generated from `train/lora_whisper.py`; do not edit the code cells by hand.
It has not been run yet: results below stay empty until you run it. Expect the first sweep to need a few hours of T4
time; Colab sessions can disconnect, so adapters are saved to Drive after every sweep point.
"""),
        _md("## 1. Setup"),
        _code("""
!nvidia-smi -L
!pip -q install "transformers>=4.44" "peft>=0.12" "accelerate>=0.33" "datasets>=2.20" soundfile librosa
from google.colab import drive
drive.mount('/content/drive')
"""),
        _md("""
## 2. Data
Put the prepared manifest and 16 kHz audio on Drive (built locally with `make data`, licence-checked sources only, see
`data/DATASETS.md`). The manifest paths in `audio` must be valid inside Colab. The held-out split is never read.
"""),
        _code("""
MANIFEST = '/content/drive/MyDrive/bolobench/manifests/manifest.jsonl'
OUT = '/content/drive/MyDrive/bolobench/adapters'
SWEEP_HOURS = [1, 2, 5, 10, 20]   # R2: WER vs training hours
EPOCHS = 3
"""),
        _md("## 3. Code (generated)"),
        _code("import os\nos.makedirs('/content/bolobench/bench', exist_ok=True)\nos.makedirs('/content/bolobench/train', exist_ok=True)"),
    ]
    for name in bench_pkg:
        src = (ROOT.parent / "bench" / name).read_text(encoding="utf-8")
        cells.append(_code(f"%%writefile /content/bolobench/bench/{name}\n{src}"))
    cells.append(_code("%%writefile /content/bolobench/bench/__init__.py\n"))
    cells.append(_code("%%writefile /content/bolobench/train/__init__.py\n"))
    cells.append(_code(f"%%writefile /content/bolobench/train/lora_whisper.py\n{train_src}"))
    cells += [
        _md("## 4. Train: data-size sweep (R2)"),
        _code("""
import sys; sys.path.insert(0, '/content/bolobench')
from train.lora_whisper import main
main(['--manifest', MANIFEST, '--sweep', *map(str, SWEEP_HOURS), '--epochs', str(EPOCHS), '--output', OUT])
"""),
        _md("""
## 5. Results
`OUT/sweep.json` holds dev WER / MER / switch-point error per training-hours point. Copy it to `results/` in the repo and
run `make report`. Then merge and export int8 locally or in Colab: `python -m train.export_int8 --adapter OUT/h20 --output ...`.
"""),
        _code("import json; print(json.dumps(json.load(open(OUT + '/sweep.json')), indent=2))"),
    ]
    return {
        "cells": cells,
        "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
