# BoloBench. `make test` needs only `make setup`; cloud targets are dry-run unless EXECUTE=1 and cost-guarded.
PY      ?= python3.12
VENV    := .venv
PYBIN   := $(VENV)/bin/python
EXECUTE ?=
APPROVE ?=
FLAGS   := $(if $(EXECUTE),--execute,) $(if $(APPROVE),--approve,)
RUNNERS ?= mock
HOURS   ?= 20
BENCH_MANIFEST ?= data/manifests/manifest.jsonl
IMAGE_TAG ?= latest

.PHONY: setup test lint data degrade bench eval-cell r4-cell train-colab train-vertex export-int8 pipeline deploy serve-local loadtest leaderboard report notebook

setup:
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements-dev.txt -r requirements-pipelines.txt

test:
	$(PYBIN) -m pytest

lint:
	$(VENV)/bin/ruff check .
	@command -v terraform >/dev/null 2>&1 && terraform fmt -check -recursive infra || \
	 (command -v tofu >/dev/null 2>&1 && tofu fmt -check -recursive infra || echo "terraform/tofu not installed: skipped fmt check")

# Offline: synthetic sample (ffmpeg tones + made-up Hinglish pairs) -> manifest. Real data: python -m data.fetch <id> --execute,
# then build records and run python -m data.manifest (see data/DATASETS.md).
data:
	$(PYBIN) -m data.synth --out data/sample
	$(PYBIN) -m data.manifest data/sample/unsplit.jsonl --out data/manifests/sample_manifest.jsonl

degrade: data
	$(PYBIN) -m data.normalise data/sample/audio data/processed/sample
	$(PYBIN) -m data.degrade data/processed/sample/8k data/degraded/sample

# Offline default uses the mock runner on the synthetic sample (results/_offline, never reported).
# Real run: make bench RUNNERS="chirp gemini whisper_small" BENCH_MANIFEST=data/manifests/manifest.jsonl [APPROVE=1]
bench:
	@if [ -f "$(BENCH_MANIFEST)" ]; then \
	  $(PYBIN) -m bench.run --manifest $(BENCH_MANIFEST) --runners $(RUNNERS) --out results/latest $(if $(APPROVE),--approve,); \
	else \
	  echo "no $(BENCH_MANIFEST): running offline on the synthetic sample"; \
	  $(PYBIN) -m bench.run --sample --runners $(RUNNERS) $(if $(APPROVE),--approve,); \
	fi

notebook:
	$(PYBIN) -m train.make_notebook

# One-cell Colab script: R2 adapters on the R1 test subset + train/test text-leakage check -> build/colab_eval_cell.py
eval-cell:
	$(PYBIN) -m train.make_eval_cell

# One-cell Colab script for R4 (diverse mixture + augmentation) -> build/colab_r4_cell.py
r4-cell:
	$(PYBIN) -m train.make_r4_cell

train-colab: notebook
	@echo "Open this notebook in Google Colab (Runtime > T4 GPU):"
	@echo "  $(CURDIR)/train/notebooks/whisper_small_lora_colab.ipynb"

train-vertex:
	$(PYBIN) -m train.vertex_job --hours $(HOURS) $(FLAGS)

export-int8:
	$(PYBIN) -m train.export_int8 --adapter $(ADAPTER) --output $(OUT) --quantization int8 $(if $(EXECUTE),--execute,)

pipeline:
	$(PYBIN) -m pipelines.pipeline --compile build/pipeline.json --submit --version $(IMAGE_TAG) $(FLAGS)

# Renders manifests into build/k8s and prints the commands; applies them only with EXECUTE=1.
deploy:
	mkdir -p build/k8s
	for f in namespace service deployment hpa gateway pod-monitoring; do \
	  $(PYBIN) -m serve.render serve/k8s/$$f.yaml > build/k8s/$$f.yaml; done
	$(PYBIN) -m serve.render serve/cloudrun/service.yaml > build/cloudrun-service.yaml
ifeq ($(EXECUTE),1)
	kubectl apply -f build/k8s/namespace.yaml -f build/k8s/service.yaml -f build/k8s/deployment.yaml \
	  -f build/k8s/hpa.yaml -f build/k8s/gateway.yaml -f build/k8s/pod-monitoring.yaml
else
	@echo "rendered build/k8s/*.yaml and build/cloudrun-service.yaml; re-run with EXECUTE=1 to kubectl apply"
endif

serve-local:
	MODEL_PATH=$${MODEL_PATH:-small} COMPUTE_TYPE=$${COMPUTE_TYPE:-int8} DEVICE=cpu \
	  $(PYBIN) -m uvicorn serve.app:app_from_env --factory --host 127.0.0.1 --port 8080

loadtest:
	$(PYBIN) -m loadtest.driver --endpoint $${ENDPOINT:-http://127.0.0.1:8080} --audio-dir $${AUDIO_DIR:-data/degraded/tel_mulaw} \
	  --platform $${PLATFORM:-gke_l4} $(FLAGS)

leaderboard:
	$(PYBIN) -m leaderboard.site --results results --out leaderboard/site

report:
	$(PYBIN) -m report.build_report
