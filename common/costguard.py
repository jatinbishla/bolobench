"""Cost guard: any script that would hit paid APIs prints an estimate and refuses above the limit unless --approve."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

DEFAULT_LIMIT_USD = 25.0


class CostGuardError(RuntimeError):
    pass


@dataclass
class CostEstimate:
    description: str
    usd: float
    lines: list[str] = field(default_factory=list)

    def render(self) -> str:
        body = "\n".join(f"  - {x}" for x in self.lines)
        return f"[cost-guard] {self.description}: estimated ${self.usd:,.2f}" + (f"\n{body}" if body else "")


def check(estimate: CostEstimate, approve: bool = False, limit_usd: float = DEFAULT_LIMIT_USD) -> None:
    """Print the estimate; raise CostGuardError above the limit unless approved."""
    print(estimate.render())
    if estimate.usd > limit_usd and not approve:
        raise CostGuardError(
            f"estimated ${estimate.usd:,.2f} exceeds ${limit_usd:,.2f}; "
            "re-run with --approve after checking current prices"
        )


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--approve", action="store_true", help="allow spend above the cost-guard limit")


def enforce(estimate: CostEstimate, approve: bool, limit_usd: float = DEFAULT_LIMIT_USD) -> None:
    """CLI helper: exit code 2 on refusal."""
    try:
        check(estimate, approve, limit_usd)
    except CostGuardError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        raise SystemExit(2) from e


def audio_minutes_cost(seconds: float, usd_per_minute: float) -> float:
    return seconds / 60.0 * usd_per_minute


def gpu_hours_cost(hours: float, usd_per_hour: float, count: int = 1) -> float:
    return hours * usd_per_hour * count
