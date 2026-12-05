"""Submission scorer: validates a submission file and scores it on the benchmark with the shared runner/metrics code.

Submission file (JSON, see leaderboard/submissions/example.json):
  {"name": "my-model", "type": "http", "endpoint": "https://example.org/asr"}      # POST {endpoint}/transcribe
  {"name": "my-model", "type": "faster_whisper", "model": "org/ct2-model-id"}      # run inside the batch Job

Security: a submitted endpoint is called from inside our cluster, so only public https hosts are accepted
(no localhost, private, link-local or metadata addresses): otherwise a submission could probe internal services.

    python -m leaderboard.scorer --submission leaderboard/submissions/my.json --manifest data/manifests/manifest.jsonl
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from bench.run import make_resolver, run_all
from bench.runners.impl import ServedRunner, WhisperLocalRunner
from common.config import get, load_config
from data.manifest import read_jsonl, select

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,48}$")
BLOCKED_HOSTS = {"localhost", "metadata.google.internal", "metadata"}


class SubmissionError(ValueError):
    pass


def _check_endpoint(url: str) -> None:
    u = urlparse(url)
    if u.scheme != "https" or not u.hostname:
        raise SubmissionError("endpoint must be an https URL")
    host = u.hostname.lower()
    if host in BLOCKED_HOSTS or host.endswith((".internal", ".local", ".localhost")):
        raise SubmissionError(f"endpoint host not allowed: {host}")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return  # a DNS name; resolution-time checks belong in the Job's egress policy
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
        raise SubmissionError(f"endpoint IP not allowed: {host}")


def validate_submission(sub: dict) -> dict:
    if not isinstance(sub, dict):
        raise SubmissionError("submission must be a JSON object")
    name = sub.get("name", "")
    if not NAME_RE.match(name):
        raise SubmissionError("name must match [a-z0-9][a-z0-9._-]{1,48}")
    typ = sub.get("type")
    if typ == "http":
        _check_endpoint(sub.get("endpoint", ""))
    elif typ == "faster_whisper":
        if not re.match(r"^[\w.-]+(/[\w.-]+)?$", sub.get("model", "")):
            raise SubmissionError("model must be a Hugging Face repo id or a model size name")
    else:
        raise SubmissionError("type must be 'http' or 'faster_whisper'")
    return sub


def runner_for(sub: dict, http_client=None, model=None):
    sub = validate_submission(sub)
    if sub["type"] == "http":
        return ServedRunner(sub["endpoint"], name=sub["name"], model_id=sub["endpoint"], client=http_client)
    r = WhisperLocalRunner(sub["model"], model=model)
    r.name = sub["name"]
    return r


def score_submission(sub: dict, records: list[dict], conditions: list[str], split: str, out_dir: str | Path,
                     degraded_dir: str | Path, dataset: str = "bolobench", **runner_kw) -> list[Path]:
    runner = runner_for(sub, **runner_kw)
    return run_all([runner], records, conditions, make_resolver(degraded_dir), split, dataset, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--manifest", default="data/manifests/manifest.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/leaderboard")
    ap.add_argument("--degraded-dir", default="data/degraded")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    sub = json.loads(Path(a.submission).read_text())
    records = select(read_jsonl(a.manifest), a.split)
    score_submission(sub, records, a.conditions or get(cfg, "bench.conditions"), a.split, a.out, a.degraded_dir)


if __name__ == "__main__":
    main()
