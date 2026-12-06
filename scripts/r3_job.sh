#!/bin/sh
# R3 inside the serve image (Cloud Run job). Env: MODELS_URI (gs://.../serve), ROOT_URI (gs://.../mucs), OUT_URI (gs://.../r3),
# LEG=gpu (default: float16, int8_float16, int8 on the L4) or LEG=cpu (int8 vs float32 on CPU, 100 clips, clean only).
set -eu
LEG="${LEG:-gpu}"
python -c "import ctranslate2; print('ctranslate2', ctranslate2.__version__, 'cuda types:', ctranslate2.get_supported_compute_types('cuda') if ctranslate2.get_cuda_device_count() else 'no GPU')"
fetch() { python -c "from serve.app import fetch_model; print(fetch_model('$MODELS_URI/h10-$1', '/models/h10-$1'), 'files')"; }
if [ "$LEG" = "gpu" ]; then
  for v in float16 int8_float16 int8; do
    fetch "$v"
    python -m bench.r3 --model-dir "/models/h10-$v" --compute-type "$v" --device cuda --root "$ROOT_URI" \
      --conditions clean16k tel_mulaw tel_loss5 tel_snr10 --out /tmp/r3out --upload-to "$OUT_URI"
    rm -rf "/models/h10-$v"
  done
else
  fetch int8
  python -m bench.r3 --model-dir /models/h10-int8 --compute-type int8 --device cpu --label int8_cpu --root "$ROOT_URI" \
    --conditions clean16k --limit 100 --out /tmp/r3out --upload-to "$OUT_URI"
  fetch float16
  python -m bench.r3 --model-dir /models/h10-float16 --compute-type float32 --device cpu --label float32_cpu --root "$ROOT_URI" \
    --conditions clean16k --limit 100 --out /tmp/r3out --upload-to "$OUT_URI"
fi
