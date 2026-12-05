"""Dataset registry: licence facts recorded BEFORE any fetcher may run.

`usable` is derived from the licence flags. Fetchers refuse anything not usable ("excluded: licence").
data/DATASETS.md is generated from this registry (python -m data.datasets --write-md) and a test keeps them in sync.

Facts here were read from the dataset cards / OpenSLR pages on 2026-12-06 (see docs/references.md). Items marked
"verify" came from search snippets or conflicting mirrors and must be re-checked on the live card before a real fetch.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

CHECKED_ON = "2026-12-06"


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    url: str
    licence: str
    size: str
    redistribution: str  # yes / no / unknown
    derivatives: str
    commercial: str
    code_mixed: str  # yes / partial / no / unknown
    note: str = ""
    fetch_kind: str = "none"  # hf | openslr | manual | none
    fetch_args: dict = field(default_factory=dict)
    download_gb: float = 0.0  # approximate size of what the fetcher would pull

    @property
    def usable(self) -> bool:
        return "yes" == self.redistribution == self.derivatives == self.commercial and self.fetch_kind != "none"

    @property
    def status(self) -> str:
        return "usable" if self.usable else "excluded: licence"


REGISTRY: tuple[Dataset, ...] = (
    Dataset(
        id="mucs2021_hi_en",
        name="MUCS 2021 sub-task 2: Hindi-English code-switching (OpenSLR SLR104)",
        url="https://openslr.org/104/",
        licence="CC BY-SA 4.0",
        size="89.86 h train + 5.18 h test, 16 kHz; 7.3 GB + 443 MB archives",
        redistribution="yes", derivatives="yes", commercial="yes", code_mixed="yes",
        note="Share-alike: derived manifests/datasets must stay CC BY-SA 4.0 with attribution; whether model weights "
             "are 'adapted material' is legally unsettled, so release adapters with this caveat. Source is spoken "
             "tutorials on technical topics, so domain differs from phone calls. Transcript script not stated on the "
             "page: inspect before writing the loader.",
        fetch_kind="openslr",
        fetch_args={
            "files": [
                "https://openslr.trmal.net/resources/104/Hindi-English_train.tar.gz",
                "https://openslr.trmal.net/resources/104/Hindi-English_test.tar.gz",
            ],
        },
        download_gb=7.75,
    ),
    Dataset(
        id="indicvoices",
        name="AI4Bharat IndicVoices (Hindi subset)",
        url="https://huggingface.co/datasets/ai4bharat/IndicVoices",
        licence="CC BY 4.0 (gated: accept terms, HF token required)",
        size="23.7K h total, 11.2K h transcribed, 22 languages; Hindi hours not stated on the card",
        redistribution="yes", derivatives="yes", commercial="yes", code_mixed="partial",
        note="Mostly extempore and conversational speech so natural code-mixing occurs, but it is not labelled. "
             "Full-length Hindi audio needs all five archives (v1-v5). Cite the IndicVoices paper.",
        fetch_kind="hf",
        fetch_args={"repo_id": "ai4bharat/IndicVoices", "config": "hindi", "needs_token": True},
        download_gb=20.0,
    ),
    Dataset(
        id="kathbath",
        name="AI4Bharat Kathbath (Hindi)",
        url="https://huggingface.co/datasets/ai4bharat/Kathbath",
        licence="CC BY 4.0 per current card (older mirrors say MIT / CC0: verify); gated",
        size="1,684 h across 12 languages, 174 GB total; Hindi share not stated",
        redistribution="yes", derivatives="yes", commercial="yes", code_mixed="no",
        note="Read speech from IndicCorp sentences, collected on phones. Good clean-Hindi training data, not code-mixed.",
        fetch_kind="hf",
        fetch_args={"repo_id": "ai4bharat/Kathbath", "config": "hindi", "needs_token": True},
        download_gb=15.0,
    ),
    Dataset(
        id="common_voice_hi",
        name="Mozilla Common Voice (Hindi)",
        url="https://datacollective.mozillafoundation.org/",
        licence="CC0 1.0",
        size="about 20 h Hindi at v11 (dated figure; check the current release)",
        redistribution="yes", derivatives="yes", commercial="yes", code_mixed="no",
        note="Read speech, small. Distribution moved to the Mozilla Data Collective (account + terms click-through), "
             "so the fetcher only prints manual steps. Useful as clean-Hindi dev data.",
        fetch_kind="manual",
        fetch_args={"instructions": "Create a Mozilla Data Collective account, accept the dataset terms, download the "
                                    "Hindi Common Voice release to data/raw/common_voice_hi/."},
        download_gb=2.0,
    ),
    Dataset(
        id="fleurs_hi",
        name="Google FLEURS (hi_in)",
        url="https://huggingface.co/datasets/google/fleurs",
        licence="CC BY 4.0",
        size="roughly 10-12 h per language (paper figure, not re-read from the card)",
        redistribution="yes", derivatives="yes", commercial="yes", code_mixed="no",
        note="Read speech of Flores sentences. Third-party repackagings (e.g. AIKosh) list CC BY-SA 4.0: use the Google "
             "source. Good clean-Hindi benchmark; not code-mixed.",
        fetch_kind="hf",
        fetch_args={"repo_id": "google/fleurs", "config": "hi_in", "needs_token": False},
        download_gb=2.0,
    ),
    Dataset(
        id="vistaar",
        name="AI4Bharat Vistaar (benchmark suite)",
        url="https://github.com/AI4Bharat/vistaar",
        licence="Code MIT; each benchmark keeps its own licence",
        size="59 benchmarks over Kathbath, FLEURS, CommonVoice, IndicTTS, MUCS, GramVaani",
        redistribution="unknown", derivatives="unknown", commercial="unknown", code_mixed="partial",
        note="A compilation, not one licence. Use the component datasets above directly; IndicTTS and GramVaani are "
             "not cleared here.",
    ),
    Dataset(
        id="mucs2021_multilingual",
        name="MUCS 2021 sub-task 1: multilingual (OpenSLR SLR103)",
        url="https://openslr.org/103/",
        licence="not verified in this pass (SLR104 is CC BY-SA 4.0)",
        size="not read",
        redistribution="unknown", derivatives="unknown", commercial="unknown", code_mixed="no",
        note="Monolingual Indian-language data, not needed for code-mixed work. Re-check the page if used.",
    ),
    Dataset(
        id="hiacc",
        name="HiACC: Hinglish adult and children code-switched corpus",
        url="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12329218/",
        licence="CC BY-NC 4.0",
        size="not recorded",
        redistribution="no", derivatives="no", commercial="no", code_mixed="yes",
        note="Non-commercial licence conflicts with an open project that may be used commercially. Excluded.",
    ),
    Dataset(
        id="noisy_hinglish_asr",
        name="addyo07/noisy-hinglish-asr (Hugging Face)",
        url="https://huggingface.co/datasets/addyo07/noisy-hinglish-asr",
        licence="Apache-2.0 on the card, but the card lists a YouTube harvest source (provenance unclear)",
        size="36.6 h, 16 kHz (Hindi, English and Hinglish splits)",
        redistribution="unknown", derivatives="unknown", commercial="unknown", code_mixed="yes",
        note="The card licence cannot grant rights the uploader may not hold over scraped YouTube audio. Excluded "
             "until provenance is documented.",
    ),
    Dataset(
        id="sonexis_hinglish",
        name="sonexis-ai/hinglish-code-switched-conversations-v1 (Hugging Face)",
        url="https://huggingface.co/datasets/sonexis-ai/hinglish-code-switched-conversations-v1",
        licence="gated; terms not confirmed",
        size="not recorded",
        redistribution="unknown", derivatives="unknown", commercial="unknown", code_mixed="yes",
        note="Conversational and code-switched, which would suit this project, but the terms were not readable without "
             "accepting access conditions. Excluded until read.",
    ),
    Dataset(
        id="datacatalyst_sample",
        name="DataCatalyst multilingual TTS sample",
        url="https://huggingface.co/datasets/DataCatalystAI/DataCatalyst_Multilingual_TTS_Sample",
        licence="DataCatalyst Evaluation License (DEL-1.0): internal evaluation only",
        size="sample",
        redistribution="no", derivatives="no", commercial="no", code_mixed="unknown",
        note="Cannot be used for model training or redistribution. Excluded.",
    ),
    Dataset(
        id="hindi_english_cs_2018",
        name="Hindi-English code-switching speech corpus (arXiv 1810.00662)",
        url="https://arxiv.org/abs/1810.00662",
        licence="no licence found",
        size="12.1 h, 77 speakers",
        redistribution="unknown", derivatives="unknown", commercial="unknown", code_mixed="yes",
        note="No licence located. Excluded until the authors confirm terms.",
    ),
)

BY_ID = {d.id: d for d in REGISTRY}


def usable() -> list[Dataset]:
    return [d for d in REGISTRY if d.usable]


def to_markdown() -> str:
    lines = [
        "# Datasets",
        "",
        f"Licences read on {CHECKED_ON} from the sources linked below. Generated from `data/datasets.py`; do not edit by hand "
        "(`python -m data.datasets --write-md`). Fetchers are code only, nothing has been downloaded.",
        "",
        "Rule: a fetcher exists only for a dataset whose licence allows redistribution, derivatives and commercial use. "
        "Everything else is marked `excluded: licence`. Items flagged *verify* must be re-read on the live card before a "
        "real fetch.",
        "",
        "| ID | Dataset | Licence | Size | Redistribute | Derivatives | Commercial | Code-mixed | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in REGISTRY:
        lines.append(
            f"| `{d.id}` | [{d.name}]({d.url}) | {d.licence} | {d.size} | {d.redistribution} | {d.derivatives} | "
            f"{d.commercial} | {d.code_mixed} | **{d.status}** |"
        )
    lines += ["", "## Notes", ""]
    for d in REGISTRY:
        if d.note:
            lines.append(f"- **`{d.id}`**: {d.note}")
    lines += [
        "",
        "## What this means for the experiments",
        "",
        "- Code-mixed evaluation: the held-out set recorded by the author (data/recorder) is the primary Hinglish set; "
        "MUCS 2021 Hindi-English test (CC BY-SA 4.0) is the only public code-mixed set cleared here, and it is technical "
        "tutorial speech.",
        "- Training for R2: MUCS Hindi-English train plus IndicVoices / Kathbath Hindi (all attribution-only or "
        "share-alike). No cleared conversational Hinglish corpus was found.",
        "- Telephony degradation is applied to these sources locally; degraded copies inherit the source licence.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write-md", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.write_md:
        out = Path(__file__).with_name("DATASETS.md")
        out.write_text(to_markdown())
        print(f"wrote {out}")
    else:
        for d in REGISTRY:
            print(f"{d.id:24s} {d.status:20s} {d.licence}")


if __name__ == "__main__":
    main()
