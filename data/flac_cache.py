"""Pre-encode WAVs to lossless FLAC next to the originals (common.cloud.audio_bytes picks the sibling up).

Run in a separate process before cloud runs: forking ffmpeg from inside a gRPC client process can deadlock.
    python -m data.flac_cache data/processed/mucs_test/16k data/degraded/mucs_r1
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data.audio import ffmpeg_exe


def encode(wav: Path) -> None:
    out = wav.with_suffix(".flac")
    if not out.exists():
        subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(wav), "-c:a", "flac", "-compression_level", "8", str(out)], check=True)


def main() -> None:
    wavs = [w for d in sys.argv[1:] for w in Path(d).rglob("*.wav")]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(encode, wavs))
    print(f"encoded {len(wavs)} files")


if __name__ == "__main__":
    main()
