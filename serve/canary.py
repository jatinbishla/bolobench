"""Canary decision logic and rollback script (pure logic + a thin kubectl wrapper).

Canary rollout: traffic steps from config (default 10 -> 50 -> 100). At each step we observe a window of the canary's
request/error/latency stats and decide:
  rollback  fast burn: the error budget is burning faster than `fast_burn_threshold` x the allowed rate, or p95 latency
            is over the SLO
  promote   `healthy_windows_to_promote` consecutive healthy windows -> next traffic step (or full promotion)
  hold      otherwise (not enough traffic or not enough healthy windows yet)

Burn rate = (observed error ratio) / (1 - availability_target). A burn rate of 14.4 over 1 hour consumes 2 percent of a
30-day budget (the standard fast-burn page threshold).

CLI (dry-run by default; --execute talks to the cluster through kubectl):
    python -m serve.canary decide --stats stats.json
    python -m serve.canary rollback --execute
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass

MIN_REQUESTS = 50  # below this a window is too small to judge


@dataclass(frozen=True)
class Slo:
    availability_target: float = 0.995
    latency_p95_ms: float = 3000.0
    fast_burn_threshold: float = 14.4
    healthy_windows_to_promote: int = 3
    steps: tuple[int, ...] = (10, 50, 100)

    @classmethod
    def from_config(cls, cfg: dict) -> Slo:
        s = cfg["slo"]
        return cls(s["availability_target"], s["latency_p95_ms"], s["fast_burn_threshold"],
                   s["healthy_windows_to_promote"], tuple(s["canary_steps"]))


@dataclass(frozen=True)
class Window:
    requests: int
    errors: int
    p95_ms: float


@dataclass(frozen=True)
class Decision:
    action: str  # promote | hold | rollback
    reason: str
    next_weight: int | None = None
    healthy: bool = False


def burn_rate(w: Window, slo: Slo) -> float:
    if w.requests == 0:
        return 0.0
    budget = 1.0 - slo.availability_target
    return (w.errors / w.requests) / budget


def decide(window: Window, healthy_streak: int, current_weight: int, slo: Slo) -> Decision:
    """Decide for one observation window. `healthy_streak` counts consecutive healthy windows BEFORE this one."""
    br = burn_rate(window, slo)
    if window.requests >= MIN_REQUESTS and br >= slo.fast_burn_threshold:
        return Decision("rollback", f"fast burn {br:.1f}x >= {slo.fast_burn_threshold}x")
    if window.requests >= MIN_REQUESTS and window.p95_ms > slo.latency_p95_ms:
        return Decision("rollback", f"p95 {window.p95_ms:.0f} ms > SLO {slo.latency_p95_ms:.0f} ms")
    if window.requests < MIN_REQUESTS:
        return Decision("hold", f"only {window.requests} requests, need {MIN_REQUESTS}")
    if br > 1.0:
        return Decision("hold", f"burn {br:.1f}x above budget but below fast-burn threshold; not counted healthy")
    streak = healthy_streak + 1
    if streak >= slo.healthy_windows_to_promote:
        higher = [s for s in slo.steps if s > current_weight]
        nxt = higher[0] if higher else 100
        return Decision("promote", f"{streak} healthy windows", nxt, healthy=True)
    return Decision("hold", f"healthy {streak}/{slo.healthy_windows_to_promote}", healthy=True)


def simulate(windows: list[Window], slo: Slo) -> list[Decision]:
    """Replay windows through the controller. Used by tests and the P2 rollout-timeline experiment."""
    weight, streak, out = slo.steps[0], 0, []
    for w in windows:
        d = decide(w, streak, weight, slo)
        out.append(d)
        if d.action == "rollback":
            break
        if d.action == "promote":
            weight, streak = d.next_weight or 100, 0
            if weight >= 100:
                break
        elif d.healthy:
            streak += 1
        elif d.reason.startswith("burn"):
            streak = 0  # above budget: the streak restarts
    return out


def parse_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text into {'name{labels}': value} (labels kept verbatim, so le= buckets stay distinct)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, _, val = line.rpartition(" ")
        try:
            out[key] = float(val)
        except ValueError:
            continue
    return out


def _sum_prefix(m: dict[str, float], prefix: str) -> float:
    return sum(v for k, v in m.items() if k.startswith(prefix))


def window_from_scrapes(before: str, after: str) -> Window:
    """Canary window = difference of two /metrics scrapes (request and error counters, latency histogram p95)."""
    b, a = parse_metrics(before), parse_metrics(after)
    req = int(_sum_prefix(a, "bolobench_requests_total") - _sum_prefix(b, "bolobench_requests_total"))
    err = int(_sum_prefix(a, "bolobench_errors_total") - _sum_prefix(b, "bolobench_errors_total"))
    # cumulative buckets: delta per le
    buckets: list[tuple[float, float]] = []
    for k, v in a.items():
        if k.startswith("bolobench_request_latency_seconds_bucket") and 'le="' in k:
            le = k.split('le="')[1].split('"')[0]
            buckets.append((float("inf") if le == "+Inf" else float(le), v - b.get(k, 0.0)))
    buckets.sort()
    p95_ms = 0.0
    total = buckets[-1][1] if buckets else 0.0
    if total > 0:
        target = 0.95 * total
        for le, cum in buckets:
            if cum >= target:
                p95_ms = (le if le != float("inf") else buckets[-2][0] * 2 if len(buckets) > 1 else 0.0) * 1000.0
                break
    return Window(req, err, p95_ms)


def run_rollout(observe, set_weight, slo: Slo, max_windows: int = 60) -> tuple[str, list[Decision]]:
    """Drive a canary rollout. `observe()` returns the next Window; `set_weight(pct)` applies a traffic split.

    Returns ("promoted" | "rolled_back" | "timeout", decisions). Rollback sets the canary weight to 0.
    """
    weight, streak, decisions = slo.steps[0], 0, []
    set_weight(weight)
    for _ in range(max_windows):
        d = decide(observe(), streak, weight, slo)
        decisions.append(d)
        if d.action == "rollback":
            set_weight(0)
            return "rolled_back", decisions
        if d.action == "promote":
            weight, streak = d.next_weight or 100, 0
            set_weight(weight)
            if weight >= 100:
                return "promoted", decisions
        elif d.healthy:
            streak += 1
        elif d.reason.startswith("burn"):
            streak = 0
    return "timeout", decisions


def kubectl_set_weights(namespace: str, route: str, stable_service: str, canary_service: str, canary_weight: int,
                        execute: bool = False, runner=subprocess.run) -> list[str]:
    """Patch HTTPRoute backend weights. Returns the command; only runs it when execute=True."""
    patch = [{"op": "replace", "path": "/spec/rules/0/backendRefs",
              "value": [{"name": stable_service, "port": 80, "weight": 100 - canary_weight},
                        {"name": canary_service, "port": 80, "weight": canary_weight}]}]
    cmd = ["kubectl", "-n", namespace, "patch", "httproute", route, "--type=json", "-p", json.dumps(patch)]
    if execute:
        runner(cmd, check=True)
    return cmd


def cloudrun_set_weights(service: str, region: str, stable_rev: str, canary_rev: str, canary_weight: int,
                         execute: bool = False, runner=subprocess.run) -> list[str]:
    """Cloud Run traffic split between two revisions. 0 sends everything to stable (the canary revision stays, idle)."""
    to = f"{stable_rev}={100 - canary_weight}" + (f",{canary_rev}={canary_weight}" if canary_weight else "")
    cmd = ["gcloud", "run", "services", "update-traffic", service, "--region", region, f"--to-revisions={to}", "--quiet"]
    if execute:
        runner(cmd, check=True)
    return cmd


def rollback(namespace: str, route: str, stable_service: str, canary_service: str, execute: bool = False,
             runner=subprocess.run) -> list[list[str]]:
    """Send 100 percent of traffic to stable and scale the canary deployment to zero."""
    cmds = [kubectl_set_weights(namespace, route, stable_service, canary_service, 0, execute, runner),
            ["kubectl", "-n", namespace, "scale", "deployment", canary_service, "--replicas=0"]]
    if execute:
        runner(cmds[1], check=True)
    return cmds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--stats", required=True, help='JSON: {"requests":..,"errors":..,"p95_ms":..,"streak":0,"weight":10}')
    for name in ("rollback", "rollout"):
        r = sub.add_parser(name)
        r.add_argument("--namespace", default="bolobench")
        r.add_argument("--route", default="bolobench")
        r.add_argument("--stable", default="bolobench-stable")
        r.add_argument("--canary", default="bolobench-canary")
        r.add_argument("--execute", action="store_true")
        if name == "rollout":
            r.add_argument("--canary-metrics-url", default="http://bolobench-canary.bolobench.svc/metrics")
            r.add_argument("--window-seconds", type=int, default=60)
    a = ap.parse_args()
    from common.config import load_config

    slo = Slo.from_config(load_config(a.config))
    if a.cmd == "decide":
        with open(a.stats) as f:
            s = json.load(f)
        dec = decide(Window(s["requests"], s["errors"], s["p95_ms"]), s.get("streak", 0), s.get("weight", slo.steps[0]), slo)
        print(json.dumps(dec.__dict__))
    elif a.cmd == "rollback":
        for c in rollback(a.namespace, a.route, a.stable, a.canary, a.execute):
            print(("RUN " if a.execute else "DRY ") + " ".join(c))
    else:
        import time
        import urllib.request

        def scrape() -> str:
            with urllib.request.urlopen(a.canary_metrics_url, timeout=10) as r:  # noqa: S310
                return r.read().decode()

        def observe() -> Window:
            before = scrape()
            time.sleep(a.window_seconds)
            return window_from_scrapes(before, scrape())

        def set_weight(pct: int) -> None:
            print(f"canary weight -> {pct}%")
            kubectl_set_weights(a.namespace, a.route, a.stable, a.canary, pct, a.execute)

        if not a.execute:
            print("dry run: would run rollout with steps", slo.steps)
            return
        outcome, decisions = run_rollout(observe, set_weight, slo)
        for d in decisions:
            print(d)
        if outcome != "promoted":
            rollback(a.namespace, a.route, a.stable, a.canary, execute=True)
            raise SystemExit(f"canary {outcome}")


if __name__ == "__main__":
    main()
