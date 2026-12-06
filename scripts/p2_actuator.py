"""Traffic actuator for the P2 canary drill: applies the weights the drill job asks for, with the operator's gcloud.

    python scripts/p2_actuator.py --prefix gs://bolobench-bolobench-results/p2/ctl --service bolobench \\
        --region asia-southeast1 --idle-exit 900

Polls <prefix>/req.json (written by loadtest.canary_drill --actuator-gcs), runs `gcloud run services update-traffic`
through serve.canary.cloudrun_set_weights, then writes <prefix>/ack.json with the same seq. Exits after --idle-exit
seconds without a new request. It only moves traffic between two revisions of one service.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.canary import cloudrun_set_weights  # noqa: E402


def _cat(uri: str) -> str | None:
    r = subprocess.run(["gcloud", "storage", "cat", uri], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--service", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--idle-exit", type=int, default=900)
    a = ap.parse_args()
    prefix, seen, last = a.prefix.rstrip("/"), None, time.monotonic()
    while time.monotonic() - last < a.idle_exit:
        raw = _cat(f"{prefix}/req.json")
        req = json.loads(raw) if raw else None
        if req and req["seq"] != seen:
            cloudrun_set_weights(a.service, a.region, req["stable"], req["canary"], int(req["weight"]), execute=True)
            subprocess.run(["gcloud", "storage", "cp", "-", f"{prefix}/ack.json"], input=json.dumps({"seq": req["seq"]}),
                           text=True, check=True, capture_output=True)
            seen, last = req["seq"], time.monotonic()
            print(time.strftime("%H:%M:%SZ", time.gmtime()), "applied", req, flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
