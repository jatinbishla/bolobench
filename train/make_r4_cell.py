"""Generate build/colab_r4_cell.py: ONE Colab cell for experiment R4 (diverse mixture + telephony/noise augmentation).

    python -m train.make_r4_cell            # writes build/colab_r4_cell.py (build/ is git-ignored); `make r4-cell` does the same

Same style as the R2 training and eval cells: the repo modules it needs are embedded in a JSON dict and written to
/content/bolobench, shell steps go through get_ipython().system. The logic is in train/r4.py, r4_data.py, r4_aug.py (unit-tested;
CPU dry run with whisper-tiny). The cell asks for a Hugging Face token with getpass (or reads Colab Secrets key HF_TOKEN).
"""

from __future__ import annotations

import json
from pathlib import Path

from train import make_eval_cell, r4

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "colab_r4_cell.py"
FILES = [
    *[f"bench/{n}" for n in ("metrics.py", "textnorm.py", "langtag.py", "lexicon.py", "results.py")],
    *[f"data/{n}" for n in ("manifest.py", "audio.py", "mucs.py", "degrade.py")],
    *[f"train/{n}" for n in ("lora_whisper.py", "colab_prep.py", "eval_r2.py", "r4_aug.py", "r4_data.py", "r4.py")],
    "data/manifests/mucs_r1_ids.json",
    "data/prompts/hinglish_prompts.txt",
]
PACKAGES = ("bench", "data", "train")


def files_blob() -> str:
    files = {f"/content/bolobench/{p}": (ROOT / p).read_text(encoding="utf-8") for p in FILES}
    files.update({f"/content/bolobench/{pkg}/__init__.py": "" for pkg in PACKAGES})
    # ASCII only and no single quotes, so the blob can sit inside a raw ''' string whatever the sources contain
    return json.dumps(files, ensure_ascii=True).replace("'", "\\u0027")


def estimate_line() -> str:
    exp = r4.expected_utts()
    e = r4.estimate(sum(exp.values()), r4.MUCS_DEV + sum(s.dev_utts for s in r4.r4_data.SPECS.values()))
    return f"about {e['total_h']:.1f} h on a free T4 (forecast, not measured; the cell prints the real mixture and a new forecast)"


def build() -> str:
    expect = make_eval_cell.expectations()
    return f'''# BoloBench R4 - Whisper-small LoRA on a diverse Hindi/Hinglish mixture + telephony/noise augmentation. ONE CELL.
# Runtime > Change runtime type > T4 GPU, paste, run. {estimate_line()}.
# Needs, done by YOU beforehand (see docs/R4_PLAN.md): accepted the terms of ai4bharat/IndicVoices and ai4bharat/Kathbath on
# huggingface.co with your account, and a READ token. The cell asks for the token with a hidden prompt (or Colab Secrets key
# HF_TOKEN). The token stays in memory: it is never written to disk, Drive, logs or the zip. Approve the Drive popup.
# Resumable: if Colab disconnects, run this cell again; finished steps (adapter, dev scores, result files) are skipped and an
# interrupted training continues from its last checkpoint. Your own recordings are NOT used here; the held-out set is scored
# on your Mac after the cloud export.
get_ipython().system('nvidia-smi -L')
import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then run the cell again."
get_ipython().system('pip -q install "transformers>=4.44" "peft>=0.12" "accelerate>=0.33" "datasets>=2.20" huggingface_hub soundfile librosa')
get_ipython().system('which ffmpeg || (apt-get -qq update && apt-get -qq install -y ffmpeg)')
from google.colab import drive
drive.mount('/content/drive')   # approve the popup; adapter, checkpoints and results are saved under MyDrive/bolobench_r4

SKIP_UNAVAILABLE = False   # True: if a gated dataset is not accessible, train without it instead of stopping (the report says so)
WITH_H10_DEV = True        # also score R2's h10 adapter (Drive bolobench_r2/h10, if present) on the same per-source dev sets
NO_AUGMENT = False         # True = ablation arm: same mixture, no augmentation (separate adapter_noaug; run in another session)
EPOCHS = 3                 # same as h10
OUT = '/content/drive/MyDrive/bolobench_r4'
EXPECT = {json.dumps(expect)}

import os, json as _json
_FILES = _json.loads(r\'\'\'{files_blob()}\'\'\')
for _p, _t in _FILES.items():
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    open(_p, 'w').write(_t)
print('wrote', len(_FILES), 'files')

import sys; sys.path.insert(0, '/content/bolobench')
from train import r4
zip_path = r4.colab_main(out=OUT, expect=EXPECT, skip_unavailable=SKIP_UNAVAILABLE, with_h10_dev=WITH_H10_DEV,
                         epochs=EPOCHS, no_augment=NO_AUGMENT)

print(\'\'\'
What to do now:
  1. The browser downloads bolobench_r4.zip (if the popup is blocked: Drive > bolobench_r4 > bolobench_r4.zip).
  2. Leave it in ~/Downloads and tell the maintainer. It unzips into results/r4/, checks train_texts.txt against your held-out
     transcripts locally, exports the adapter from Drive (cloud export job), and scores the held-out set on your Mac.
  3. The adapter itself stays in Drive: MyDrive/bolobench_r4/adapter (about 100 MB). Do not delete it.
\'\'\')
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception as e:
    print('download from Drive instead:', e)
'''


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
