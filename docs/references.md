# References and doc findings

Read on 2026-12-06 while building step 1 of PLAN.md section 7 (offline). Doc sites now live on `docs.cloud.google.com`
(the old `cloud.google.com/...` URLs redirect). Model IDs, regions and prices are config inputs, not facts baked into code:
re-check each page before the first paid run.

## Google Cloud

| Topic | URL | What was used |
|---|---|---|
| Speech-to-Text v2: Chirp 3 | https://docs.cloud.google.com/speech-to-text/docs/models/chirp-3 | Model ID `chirp_3`; regional/multi-regional endpoint only, "isn't available on the `global` endpoint"; `language_codes=["auto"]` picks the dominant language (no mention of code-switching); word timestamps in Recognize/BatchRecognize only |
| Speech-to-Text v2: language table | https://docs.cloud.google.com/speech-to-text/docs/languages | hi-IN and en-IN rows (see findings below) |
| Gemini audio understanding (Vertex) | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/audio-understanding | `google-genai` client, `Part.from_uri` example, formats (wav, mp3, flac, aac, ogg, webm, pcm), inline data up to 256 MB, example model `gemini-3.8-flash` |
| Cloud Run GPU | https://docs.cloud.google.com/run/docs/configuring/services/gpu | L4 regions, >= 4 vCPU / 16 GiB, one GPU per instance, `nodeSelector run.googleapis.com/accelerator: nvidia-l4`, instance-based billing, zonal redundancy annotation, scale to zero |
| GKE Autopilot GPUs | https://docs.cloud.google.com/kubernetes-engine/docs/how-to/autopilot-gpus | `cloud.google.com/gke-accelerator: nvidia-l4`, `nvidia.com/gpu` limit (1/2/4/8), both type and count required |
| Vertex AI Pipelines: build | https://docs.cloud.google.com/vertex-ai/docs/pipelines/build-pipeline | KFP SDK v2 (`kfp>=2,<3`), `@dsl.pipeline`, `Compiler().compile` |
| Vertex AI Pipelines: run | https://docs.cloud.google.com/vertex-ai/docs/pipelines/run-pipeline | `aiplatform.PipelineJob(...).submit()` |
| Vertex custom training jobs | https://docs.cloud.google.com/vertex-ai/docs/training/create-custom-job | `CustomJob`, `worker_pool_specs` (`machine_spec`, `container_spec`) |

## Models and tooling

| Topic | URL | What was used |
|---|---|---|
| CTranslate2 / faster-whisper int8 | https://huggingface.co/mukowaty/faster-whisper-int8 and other model cards found by search | `ct2-transformers-converter --model ... --quantization int8 --copy_files tokenizer.json preprocessor_config.json`; `compute_type=int8` on CPU, `int8_float16` on GPU when VRAM is tight |
| PEFT LoRA for Whisper | https://huggingface.co/docs/peft/main/task_guides/int8-asr | LoRA on attention projections, `merge_and_unload()` before conversion. The PEFT index page fetched returned no usable detail, so `LoraConfig` values (r=32, alpha=64, q_proj/v_proj) come from the task guide pattern and are untested |
| KFP v2 container components | https://kubeflow.org/docs/components/pipelines/v2/migration | Migration notes; container image must be a literal string (found by compiling) |

## Datasets

All dataset links, licences and sizes are in [`data/DATASETS.md`](../data/DATASETS.md) (generated from `data/datasets.py`).
Primary sources: https://openslr.org/104/ (MUCS 2021 Hindi-English), https://huggingface.co/datasets/ai4bharat/IndicVoices,
https://huggingface.co/datasets/ai4bharat/Kathbath, https://huggingface.co/datasets/google/fleurs,
https://github.com/AI4Bharat/vistaar, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12329218/ (HiACC).

## Findings that change the plan

1. **Chirp 3 region and language coverage.** `chirp_3` is not available on the global endpoint, and in the language table
   fetched it lists hi-IN under `eu` (en-IN under `eu` and `us`); `chirp` and `chirp_2` list hi-IN and en-IN under
   `asia-southeast1` and `europe-west4`. The fetched table was truncated, so hi-IN for `chirp_3` in `us` is unconfirmed.
   Change made: `gcp.speech_location` defaults to `eu`. Action before R1: query the Locations API and benchmark `chirp_2`
   as well as `chirp_3`. Chirp 3 auto language detection picks one dominant language per request, so it may be weak at
   mid-sentence switching: that is exactly what R1 measures, but pass `["hi-IN", "en-IN"]` explicitly rather than `auto`.
   Public data and the held-out recordings leave India for `eu`; do not send anything private there.
2. **Cloud Run GPU region.** L4 is offered in `asia-southeast1`, `europe-west1/4`, `us-central1`, `us-east4`; `asia-south1`
   (Mumbai) is by invitation only. Default quota is 3 L4 per region with zonal redundancy off. Change made:
   `gcp.gpu_region` is `asia-southeast1`, zonal redundancy is disabled in both the YAML and Terraform. Expect extra
   latency from India compared with the GKE cluster in `asia-south1` (a P1 finding to measure, not assume).
3. **GKE Autopilot L4 needs both selector and count.** Manifests set `cloud.google.com/gke-accelerator: nvidia-l4` and
   `nvidia.com/gpu: 1`; HPA `maxReplicas` stays small because L4 quota is the real cap.
4. **KFP container components need a literal image.** A pipeline parameter cannot be the image, so
   `pipelines/pipeline.py` bakes the train image in at compile time from `config.yaml` (`make_pipeline(image, serve_image)`).
   This changes the PLAN sketch where the image would be a run-time parameter.
5. **Gemini on Vertex.** The current docs example uses `gemini-3.8-flash`, `HttpOptions(api_version="v1")` and environment
   variables (`GOOGLE_GENAI_USE_ENTERPRISE`, location `global`) instead of passing `vertexai=True`. The wrapper in
   `common/cloud.py` passes `vertexai=True` explicitly and uses `Part.from_bytes`, which the page does not cover:
   verify both on the first call. The model ID is config, so swapping to the cheapest model that works is one line.
6. **No cleared conversational Hinglish corpus.** The only public code-mixed set that passes the licence check is MUCS 2021
   Hindi-English (CC BY-SA 4.0, about 90 h train + 5 h test), and it is technical spoken-tutorial speech, not phone
   conversation. IndicVoices (CC BY 4.0, gated) has natural code-mixing but unlabelled. Consequences: the author's
   held-out recordings become the primary Hinglish evaluation, R1 on public data is MUCS test, and R2 results on MUCS
   should be read as "tutorial-domain Hinglish". CC BY-SA also means derived manifests must be share-alike; whether adapter
   weights count as adapted material is legally unsettled and is flagged in `data/DATASETS.md`.
7. **Common Voice moved.** Hindi Common Voice is now distributed through the Mozilla Data Collective (account and terms
   click-through), so its fetcher is manual-only.
8. **int8 export order.** The CTranslate2 converter takes a saved Transformers checkpoint, so `train/export_int8.py`
   merges the LoRA adapter and saves the merged model before converting. Use `int8_float16` rather than pure `int8` on
   the L4 if memory allows; R3 compares both.
9. **Local tooling.** `python3.12` was not installed and was added with Homebrew. `terraform` was not installed and the
   Homebrew formula failed (Command Line Tools too old), so **OpenTofu 1.13** (`tofu`) was used for
   `init -backend=false`, `validate` and `fmt -check`. The HCL is written for Terraform >= 1.6 and CI runs real
   Terraform; re-run `terraform validate` once Terraform is installed.
