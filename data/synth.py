"""Tiny synthetic sample so metrics and pipelines run offline.

Audio is ffmpeg-generated tones (NOT speech). Reference and hypothesis texts are made-up Hinglish pairs with a known,
hand-countable number of errors. The sample only proves that the plumbing runs; it says nothing about any model.
`mock_hyp` on each record is what the `mock` runner returns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data.audio import run_ffmpeg
from data.manifest import write_jsonl

# (reference, hypothesis, entities). Made up. Errors are intentional.
PAIRS: list[tuple[str, str, list[str]]] = [
    ("kal meeting hai 5 baje", "kal meeting hai 6 baje", []),
    ("मुझे अपना account number बताइए", "मुझे अपना account number बताइए", ["account"]),
    ("main office जा रहा हूँ", "मैं ऑफिस जा रहा हूँ", []),
    ("आपका order कल तक deliver हो जाएगा", "आपका order कल तक deliver हो जाएगा", []),
    ("please मेरा पैसा refund कर दीजिए", "please मेरा पैसा fund कर दीजिए", []),
    ("तीन सौ पचास rupaye ka bill hai", "तीन सौ पचास rupaye ka bill hai", ["350"]),
    ("Rohit se baat karni hai", "Rohit se baat karni hai", ["Rohit"]),
    ("मेरा phone number 9876543210 hai", "मेरा phone number 9876543210 hai", ["9876543210"]),
    ("ये plan बहुत महंगा है", "ये plan बहुत मंहगा है", []),
    ("kya aap mujhe call back kar sakte hain", "kya aap mujhe call back kar sakte hain", []),
    ("OTP भेज दिया है check kar lijiye", "OTP भेज दिया है chek kar lijiye", ["OTP"]),
    ("Priya ka address mail kar do", "Priya ka address male kar do", ["Priya"]),
]
SPEAKERS = ["spk_a", "spk_b", "spk_c", "spk_d", "spk_e", "spk_f"]


def make_tone(path: Path, freq: int, seconds: float, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}:sample_rate={sample_rate}",
                "-ac", "1", "-c:a", "pcm_s16le", str(path)])


def make_sample(out_dir: str | Path, seconds: float = 2.0) -> Path:
    """Write <out_dir>/audio/*.wav and <out_dir>/unsplit.jsonl; return the JSONL path."""
    out_dir = Path(out_dir)
    records = []
    for i, (ref, hyp, ents) in enumerate(PAIRS):
        uid = f"synth_{i:03d}"
        wav = out_dir / "audio" / f"{uid}.wav"
        make_tone(wav, 220 + 40 * i, seconds)
        records.append({
            "id": uid, "speaker": SPEAKERS[i % len(SPEAKERS)], "audio": str(wav), "text": ref,
            "duration_s": seconds, "source": "synthetic", "entities": ents, "mock_hyp": hyp,
        })
    # two "held-out" utterances with their own speaker, to exercise the held-out path
    for j in range(2):
        uid = f"synth_held_{j}"
        wav = out_dir / "audio" / f"{uid}.wav"
        make_tone(wav, 700 + 50 * j, seconds)
        ref, hyp, ents = PAIRS[j]
        records.append({"id": uid, "speaker": "me", "audio": str(wav), "text": ref, "duration_s": seconds,
                        "source": "heldout", "entities": ents, "mock_hyp": hyp})
    path = out_dir / "unsplit.jsonl"
    write_jsonl(path, records)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/sample")
    a = ap.parse_args()
    p = make_sample(a.out)
    print(f"synthetic sample written: {p}")


if __name__ == "__main__":
    main()
