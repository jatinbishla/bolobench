# README research: how strong speech and ML repos present themselves

Read on 2026-12-07 from the live GitHub pages. Each entry lists section order, how results are shown, badges, quickstart length, and how limitations, licence and citation are handled.

## openai/whisper (https://github.com/openai/whisper)

- **Order:** title with a text-link row (blog, paper, model card, Colab) -> Approach (one diagram) -> Setup -> Available models and languages (table + per-language WER chart) -> Command-line usage -> Python usage -> More examples -> License.
- **Results:** one table (size, parameters, VRAM, relative speed) and one chart (WER by language). Everything else is deferred to the paper.
- **Badges:** none; text links only.
- **Quickstart:** short. The Python call is about six lines; setup is the long part (per-OS ffmpeg commands).
- **Limitations / licence / citation:** no limitations section (a note that performance varies by language and that `turbo` is not trained for translation); licence is one line (MIT); no BibTeX in the README.

## SYSTRAN/faster-whisper (https://github.com/SYSTRAN/faster-whisper)

- **Order:** one-line description -> Benchmark (four sub-tables) -> Requirements -> Installation (one `pip` line, other methods collapsed) -> Usage (basic, batched, word timestamps, VAD) -> Community integrations -> Model conversion -> Comparing performance.
- **Results:** Markdown tables only, placed near the top, each with its hardware and settings stated underneath (precision, beam size, time, memory). A closing section tells readers how to benchmark fairly against it (same beam size, threads).
- **Badges:** two (CI status, PyPI version).
- **Quickstart:** one install command, about ten lines of Python.
- **Limitations / licence / citation:** limitations only as practical warnings (CUDA 12 and cuDNN 9 requirement, `transcribe` returns a lazy generator); licence in the sidebar; no citation.

## huggingface/distil-whisper (https://github.com/huggingface/distil-whisper)

- **Order:** title with text links (paper, models, Colab, training code) -> one-paragraph claim (6x faster, about 49% smaller, within 1% WER) -> results table -> model recommendation -> a note callout with the main limitation (English only) -> Usage -> "Why use it" (five numbered benefits, each with a chart) -> Approach -> Training code -> Acknowledgements -> Citation -> licence.
- **Results:** a compact table up front with the best value in bold, then one chart per claim further down.
- **Badges:** none.
- **Quickstart:** long (several code blocks before the first output), but split into short-form, long-form and speculative decoding.
- **Limitations / licence / citation:** the limitation is a callout box high up, not buried; BibTeX for both this work and the base model; acknowledgements name the compute sponsor.

## AI4Bharat/vistaar (https://github.com/AI4Bharat/vistaar)

- **Order:** title and one-paragraph summary -> Benchmarks (two WER tables) -> table of contents -> Resources (datasets and checkpoints tables) -> Tutorials (setup, evaluate, infer, train) -> License -> Contributors -> Contact -> Acknowledgements.
- **Results:** tables only, directly under the intro. Per-language rows, an average column, lowest WER in bold, a second table against public and commercial systems.
- **Badges:** none.
- **Quickstart:** setup is two commands; evaluation and inference are one command each plus a manifest example; the training command is long.
- **Limitations / licence / citation:** short MIT statement; a documented workaround for the one unsupported language; no dedicated limitations section.

## huggingface/open_asr_leaderboard (https://github.com/huggingface/open_asr_leaderboard)

- **Order:** what the repo is -> Datasets (bulleted, each linked) -> Evaluate a model (numbered steps with hardware and cost) -> Local evaluation -> Benchmark fitting -> Contributing -> Miscellaneous (normalizer changes) -> Citation.
- **Results:** none in the README; it documents how a number is produced (what each run prints, which metric per language: CER for Chinese, a different score for code). The leaderboard lives elsewhere.
- **Badges:** none.
- **Quickstart:** a numbered procedure with a hardware and price table.
- **Limitations / licence / citation:** states evaluation protocol caveats (normaliser, private datasets, overfitting check); BibTeX block at the end; Apache-2.0 in the sidebar.

## karpathy/nanoGPT (https://github.com/karpathy/nanoGPT)

- **Order:** title with a status notice at the very top (deprecated, points to a successor) -> intro and one loss-curve image -> install (one line, each dependency explained) -> quick start (GPU, CPU, Apple Silicon paths) -> reproducing GPT-2 -> baselines (one table) -> finetuning -> sampling -> efficiency notes -> todos -> troubleshooting -> acknowledgements.
- **Results:** one chart and one table; elsewhere numbers appear inline in the sentence that states the command and the time it took ("about 3 minutes", "about 4 days").
- **Badges:** none.
- **Quickstart:** the longest section, but runnable at three scales so a reader sees output in minutes.
- **Limitations / licence / citation:** limitations stated where they apply (needs an 8-GPU node, OpenWebText is an approximation, `torch.compile` caveats) plus an honest todo list; no BibTeX.

## facebookresearch/seamless_communication (https://github.com/facebookresearch/seamless_communication)

- **Order:** hero image -> intro -> links/demo table -> one subsection per model -> What's new (dated) -> Quick start -> Resources (checkpoint tables) -> Libraries -> Legacy -> Citation -> License.
- **Results:** none inline; model tables carry a link to downloadable metrics, quality claims are deferred to the paper.
- **Badges:** none.
- **Quickstart:** short: one install command and a few CLI examples, with pointers to per-model READMEs.
- **Limitations / licence / citation:** licence split by artifact (code MIT, models CC-BY-NC, others under their own licence); BibTeX placed before the licence; platform support noted where it bites.

## Patterns to adopt

1. **Lead with one result, not a feature list.** Whisper, Distil-Whisper and nanoGPT all put a single table or chart within the first screen. BoloBench opens with an at-a-glance figure and a three-line summary that includes the loss.
2. **Put the main limitation near the top.** Distil-Whisper uses a note callout right after the results. BoloBench gets a short "read this first" note on the held-out set plus a full Limits section later.
3. **State the settings under every results table** (faster-whisper: hardware, precision, beam). Every BoloBench table says set, size, precision, metric direction.
4. **Bold the best value per row** (Distil-Whisper, Vistaar). Done in the results tables, including rows where a cloud model wins.
5. **Tables for exact numbers, a chart for the shape** (Whisper: table plus per-language chart). Each experiment gets one chart and keeps its numbers in a table.
6. **Keep the quickstart to one install line and about ten lines of code** (faster-whisper, Whisper). A short "run the model" snippet is separate from the longer "reproduce the benchmark" commands.
7. **Document how a number is produced, not only the number** (open_asr_leaderboard: normaliser, metric per language). The README links the metric definition and the exact result files.
8. **Tell readers how to compare fairly** (faster-whisper's "Comparing performance"). A note on matching precision, normalisation and decoding before comparing with these numbers.
9. **Split the licence by artifact** (Seamless). Code, adapters, datasets each get their own line.
10. **Include BibTeX and acknowledgements at the end** (Distil-Whisper, Seamless, open_asr_leaderboard). BibTeX for the repo; dataset credits listed.
11. **Few, true badges, or none.** The reference repos use zero to two (CI, PyPI). Only licence, Python version and a CI badge that is verifiably green.
12. **Pair every claim with a runnable command and its cost** (nanoGPT, open_asr_leaderboard price table). The reproduce section lists what costs money and the cost guard.
