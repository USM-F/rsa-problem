"""Demand sorting helpers for deterministic outputs."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple

_DEMAND_RE = re.compile(r"^d(\d+)$")


def sort_demands(demands: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return demands sorted by (width, numeric_id, id)."""
    ds = list(demands)
    return sorted(ds, key=_key)


def _key(d: Dict[str, Any]) -> Tuple[int, int, str]:
    """Build a stable sort key from a demand record."""
    width = _as_int(d.get("width"), default=0)
    did = str(d.get("id", ""))
    m = _DEMAND_RE.match(did)
    num = int(m.group(1)) if m else 10**12
    return width, num, did


def _as_int(v: Any, *, default: int) -> int:
    """Convert value to int safely."""
    try:
        return int(v)
    except Exception:
        return int(default)
