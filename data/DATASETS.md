# Datasets

Licences read on 2026-12-06 from the sources linked below. Generated from `data/datasets.py`; do not edit by hand (`python -m data.datasets --write-md`). Fetchers are code only, nothing has been downloaded.

Rule: a fetcher exists only for a dataset whose licence allows redistribution, derivatives and commercial use. Everything else is marked `excluded: licence`. Items flagged *verify* must be re-read on the live card before a real fetch.

| ID | Dataset | Licence | Size | Redistribute | Derivatives | Commercial | Code-mixed | Status |
|---|---|---|---|---|---|---|---|---|
| `mucs2021_hi_en` | [MUCS 2021 sub-task 2: Hindi-English code-switching (OpenSLR SLR104)](https://openslr.org/104/) | CC BY-SA 4.0 | 89.86 h train + 5.18 h test, 16 kHz; 7.3 GB + 443 MB archives | yes | yes | yes | yes | **usable** |
| `indicvoices` | [AI4Bharat IndicVoices (Hindi subset)](https://huggingface.co/datasets/ai4bharat/IndicVoices) | CC BY 4.0 (gated: accept terms, HF token required) | 23.7K h total, 11.2K h transcribed, 22 languages; Hindi hours not stated on the card | yes | yes | yes | partial | **usable** |
| `kathbath` | [AI4Bharat Kathbath (Hindi)](https://huggingface.co/datasets/ai4bharat/Kathbath) | CC BY 4.0 per current card (older mirrors say MIT / CC0: verify); gated | 1,684 h across 12 languages, 174 GB total; Hindi share not stated | yes | yes | yes | no | **usable** |
| `common_voice_hi` | [Mozilla Common Voice (Hindi)](https://datacollective.mozillafoundation.org/) | CC0 1.0 | about 20 h Hindi at v11 (dated figure; check the current release) | yes | yes | yes | no | **usable** |
| `fleurs_hi` | [Google FLEURS (hi_in)](https://huggingface.co/datasets/google/fleurs) | CC BY 4.0 | roughly 10-12 h per language (paper figure, not re-read from the card) | yes | yes | yes | no | **usable** |
| `vistaar` | [AI4Bharat Vistaar (benchmark suite)](https://github.com/AI4Bharat/vistaar) | Code MIT; each benchmark keeps its own licence | 59 benchmarks over Kathbath, FLEURS, CommonVoice, IndicTTS, MUCS, GramVaani | unknown | unknown | unknown | partial | **excluded: licence** |
| `mucs2021_multilingual` | [MUCS 2021 sub-task 1: multilingual (OpenSLR SLR103)](https://openslr.org/103/) | not verified in this pass (SLR104 is CC BY-SA 4.0) | not read | unknown | unknown | unknown | no | **excluded: licence** |
| `hiacc` | [HiACC: Hinglish adult and children code-switched corpus](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12329218/) | CC BY-NC 4.0 | not recorded | no | no | no | yes | **excluded: licence** |
| `noisy_hinglish_asr` | [addyo07/noisy-hinglish-asr (Hugging Face)](https://huggingface.co/datasets/addyo07/noisy-hinglish-asr) | Apache-2.0 on the card, but the card lists a YouTube harvest source (provenance unclear) | 36.6 h, 16 kHz (Hindi, English and Hinglish splits) | unknown | unknown | unknown | yes | **excluded: licence** |
| `sonexis_hinglish` | [sonexis-ai/hinglish-code-switched-conversations-v1 (Hugging Face)](https://huggingface.co/datasets/sonexis-ai/hinglish-code-switched-conversations-v1) | gated; terms not confirmed | not recorded | unknown | unknown | unknown | yes | **excluded: licence** |
| `datacatalyst_sample` | [DataCatalyst multilingual TTS sample](https://huggingface.co/datasets/DataCatalystAI/DataCatalyst_Multilingual_TTS_Sample) | DataCatalyst Evaluation License (DEL-1.0): internal evaluation only | sample | no | no | no | unknown | **excluded: licence** |
| `hindi_english_cs_2018` | [Hindi-English code-switching speech corpus (arXiv 1810.00662)](https://arxiv.org/abs/1810.00662) | no licence found | 12.1 h, 77 speakers | unknown | unknown | unknown | yes | **excluded: licence** |

## Notes

- **`mucs2021_hi_en`**: Share-alike: derived manifests/datasets must stay CC BY-SA 4.0 with attribution; whether model weights are 'adapted material' is legally unsettled, so release adapters with this caveat. Source is spoken tutorials on technical topics, so domain differs from phone calls. Transcript script not stated on the page: inspect before writing the loader.
- **`indicvoices`**: Mostly extempore and conversational speech so natural code-mixing occurs, but it is not labelled. Full-length Hindi audio needs all five archives (v1-v5). Cite the IndicVoices paper.
- **`kathbath`**: Read speech from IndicCorp sentences, collected on phones. Good clean-Hindi training data, not code-mixed.
- **`common_voice_hi`**: Read speech, small. Distribution moved to the Mozilla Data Collective (account + terms click-through), so the fetcher only prints manual steps. Useful as clean-Hindi dev data.
- **`fleurs_hi`**: Read speech of Flores sentences. Third-party repackagings (e.g. AIKosh) list CC BY-SA 4.0: use the Google source. Good clean-Hindi benchmark; not code-mixed.
- **`vistaar`**: A compilation, not one licence. Use the component datasets above directly; IndicTTS and GramVaani are not cleared here.
- **`mucs2021_multilingual`**: Monolingual Indian-language data, not needed for code-mixed work. Re-check the page if used.
- **`hiacc`**: Non-commercial licence conflicts with an open project that may be used commercially. Excluded.
- **`noisy_hinglish_asr`**: The card licence cannot grant rights the uploader may not hold over scraped YouTube audio. Excluded until provenance is documented.
- **`sonexis_hinglish`**: Conversational and code-switched, which would suit this project, but the terms were not readable without accepting access conditions. Excluded until read.
- **`datacatalyst_sample`**: Cannot be used for model training or redistribution. Excluded.
- **`hindi_english_cs_2018`**: No licence located. Excluded until the authors confirm terms.

## What this means for the experiments

- Code-mixed evaluation: the held-out set recorded by the author (data/recorder) is the primary Hinglish set; MUCS 2021 Hindi-English test (CC BY-SA 4.0) is the only public code-mixed set cleared here, and it is technical tutorial speech.
- Training for R2: MUCS Hindi-English train plus IndicVoices / Kathbath Hindi (all attribution-only or share-alike). No cleared conversational Hinglish corpus was found.
- Telephony degradation is applied to these sources locally; degraded copies inherit the source licence.
