"""Generate build/colab_eval_cell.py: ONE Colab cell that scores the R2 adapters on the R1 test subset and checks text leakage.

    python -m train.make_eval_cell            # writes build/colab_eval_cell.py (build/ is git-ignored); `make eval-cell` does the same

Same style as the R2 training cell: the repo modules it needs are embedded in a JSON dict and written to /content/bolobench,
shell steps go through get_ipython().system. The logic lives in train/eval_r2.py (unit-tested, CPU dry-run with whisper-tiny).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "colab_eval_cell.py"
FILES = [  # repo path -> path inside Colab's /content/bolobench
    *[f"bench/{n}" for n in ("metrics.py", "textnorm.py", "langtag.py", "lexicon.py", "results.py")],
    *[f"data/{n}" for n in ("manifest.py", "audio.py", "mucs.py", "degrade.py")],
    *[f"train/{n}" for n in ("lora_whisper.py", "colab_prep.py", "eval_r2.py")],
    "data/manifests/mucs_r1_ids.json",
]
PACKAGES = ("bench", "data", "train")


def expectations(sweep_path: Path = ROOT / "results" / "r2" / "sweep.json") -> dict:
    """What R2's sweep.json says, so the cell can assert it rebuilt the same dev set / train subsets and reproduced dev scores."""
    s = json.loads(sweep_path.read_text(encoding="utf-8"))
    return {"dev_ids_sha1": s["dev_set"]["ids_sha1"], "seed": s["seed"],
            "n_train_utts": {f"{p['hours_requested']:g}": p["n_train_utts"] for p in s["points"]},
            "dev_mer": {"zeroshot": s["baseline"]["mer"], **{f"{p['hours_requested']:g}": p["mer"] for p in s["points"]}}}


def files_blob() -> str:
    files = {f"/content/bolobench/{p}": (ROOT / p).read_text(encoding="utf-8") for p in FILES}
    files.update({f"/content/bolobench/{pkg}/__init__.py": "" for pkg in PACKAGES})
    # ASCII only and no single quotes, so the blob can sit inside a raw ''' string whatever the sources contain
    return json.dumps(files, ensure_ascii=True).replace("'", "\\u0027")


def estimate_line() -> str:
    from train import eval_r2

    plan = eval_r2.make_plan()
    full, parts = eval_r2.estimate_minutes(plan)
    cached, _ = eval_r2.estimate_minutes(plan, train_cached=True)
    return f"about {full / 60:.1f} h on a T4 ({cached / 60:.1f} h if /content/r2_data from the training session still exists)"


def build() -> str:
    expect = expectations()
    return f'''# BoloBench R2 follow-up - score the R2 adapters on the R1 test subset + text-leakage check. ONE CELL.
# Runtime > Change runtime type > T4 GPU, paste, run. {estimate_line()}. Approve the Drive popup.
# Resumable: if Colab disconnects, run this cell again; finished decodes and result files are skipped.
# Needs Drive /bolobench_r2/h1 h2 h5 h10 (the adapters from the training cell). Nothing is uploaded from your computer.
get_ipython().system('nvidia-smi -L')
import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then run the cell again."
get_ipython().system('pip -q install "transformers>=4.44" "peft>=0.12" "accelerate>=0.33" soundfile librosa')
get_ipython().system('which ffmpeg || (apt-get -qq update && apt-get -qq install -y ffmpeg)')
from google.colab import drive
drive.mount('/content/drive')   # approve the popup; adapters are read from it and results are written back to it

ALL_ADAPTERS_ALL_CONDITIONS = False   # True: h1/h2/h5 on all 4 conditions too (about 15 more minutes)
OUT = '/content/drive/MyDrive/bolobench_r2'   # adapters live here; results go to OUT/eval
EXPECT = {json.dumps(expect)}

import os, json as _json
_FILES = _json.loads(r\'\'\'{files_blob()}\'\'\')
for _p, _t in _FILES.items():
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    open(_p, 'w').write(_t)
print('wrote', len(_FILES), 'files')

import sys; sys.path.insert(0, '/content/bolobench')
from train import eval_r2
zip_path = eval_r2.colab_main(out=OUT, expect=EXPECT, all_conditions=ALL_ADAPTERS_ALL_CONDITIONS)

print(\'\'\'
What to do now:
  1. The browser downloads bolobench_r2_eval.zip (if the popup is blocked: Drive > bolobench_r2 > eval > bolobench_r2_eval.zip).
  2. Leave it in ~/Downloads and tell the maintainer; it unzips it into results/r2/eval/ and runs make report.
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
