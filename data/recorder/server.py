"""Local recorder for the held-out Hinglish set. Standard library only; audio never leaves this machine.

    python -m data.recorder.server            # then open http://127.0.0.1:8765

Shows one prompt at a time, records from the microphone in the browser, and saves
  data/heldout/audio/<id>.wav   (16 kHz mono, converted with ffmpeg)
  data/heldout/heldout.jsonl    (id, speaker, audio, text = what was actually said, prompt, source="heldout")
`text` is editable in the page: if you said something different from the prompt, fix it before saving so the
reference matches the audio. Re-recording a prompt overwrites it. data/heldout/ is git-ignored.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
PROMPTS = HERE.parent / "prompts" / "hinglish_prompts.txt"
DEFAULT_OUT = HERE.parent / "heldout"


def load_prompts(path: Path = PROMPTS) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        text, _, ents = line.partition("|")
        out.append({
            "id": f"hb_{len(out):03d}",
            "text": text.strip(),
            "entities": [e.strip() for e in ents.split(";") if e.strip()],
        })
    return out


def to_wav16k(raw: bytes, dst: Path) -> None:
    """Convert whatever the browser sent (webm/ogg/wav) to 16 kHz mono PCM WAV."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        tmp.write(raw)
        tmp.flush()
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", tmp.name, "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(dst)], check=True)


def upsert_record(out_dir: Path, record: dict) -> None:
    path = out_dir / "heldout.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    rows = [r for r in rows if r["id"] != record["id"]] + [record]
    rows.sort(key=lambda r: r["id"])
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def status(out_dir: Path) -> dict:
    path = out_dir / "heldout.jsonl"
    done = [json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    return {"recorded": done}


def make_handler(out_dir: Path, prompts: list[dict], speaker: str):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/prompts":
                self._send(200, json.dumps({"prompts": prompts, "speaker": speaker, **status(out_dir)},
                                           ensure_ascii=False).encode())
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path != "/api/save":
                return self._send(404, b'{"error":"not found"}')
            q = parse_qs(u.query)
            pid = q.get("id", [""])[0]
            text = q.get("text", [""])[0].strip()
            prompt = next((p for p in prompts if p["id"] == pid), None)
            if prompt is None or not text:
                return self._send(400, b'{"error":"unknown prompt id or empty text"}')
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            wav = out_dir / "audio" / f"{pid}.wav"
            try:
                to_wav16k(raw, wav)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                return self._send(500, json.dumps({"error": f"ffmpeg failed: {e}"}).encode())
            with wave.open(str(wav)) as w:
                dur = w.getnframes() / w.getframerate()
            upsert_record(out_dir, {
                "id": pid, "speaker": speaker, "audio": str(wav), "text": text, "prompt": prompt["text"],
                "duration_s": round(dur, 3), "source": "heldout", "entities": prompt["entities"],
            })
            self._send(200, json.dumps({"ok": True, "duration_s": dur}).encode())

        def log_message(self, *a):  # keep the console quiet
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--speaker", default="speaker_heldout", help="speaker id stored in the manifest")
    a = ap.parse_args()
    prompts = load_prompts()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.out, prompts, a.speaker))
    print(f"{len(prompts)} prompts. Recorder at http://127.0.0.1:{a.port}  (saving to {a.out})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
