"""Config loading. All model IDs, project, region, bucket names and prices come from config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml, falling back to config.example.yaml when it does not exist."""
    candidates = [Path(path)] if path else [ROOT / "config.yaml", ROOT / "config.example.yaml"]
    for p in candidates:
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}
    raise FileNotFoundError(f"no config found in {[str(c) for c in candidates]}")


def get(cfg: dict[str, Any], dotted: str, default: Any = ...) -> Any:
    """cfg['a']['b'] via get(cfg, 'a.b'). Raises KeyError when missing and no default is given."""
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            if default is ...:
                raise KeyError(f"missing config key: {dotted}")
            return default
        cur = cur[part]
    return cur
