"""Lightweight time and memory usage tracking."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    import resource
except ImportError:
    resource = None


@dataclass(frozen=True)
class ResourceUsage:
    """Resource usage snapshot for a single measured block."""

    wall_time_sec: float
    max_rss_mb: Optional[float]
    max_rss_delta_mb: Optional[float]

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "solve_wall_time_sec": float(self.wall_time_sec),
            "max_rss_mb": None if self.max_rss_mb is None else float(self.max_rss_mb),
            "max_rss_delta_mb": (
                None if self.max_rss_delta_mb is None else float(self.max_rss_delta_mb)
            ),
        }


class ResourceMonitor:
    """Context manager measuring wall time and best-effort max RSS."""

    def __init__(self) -> None:
        self._t0 = 0.0
        self._rss0 = _get_max_rss_bytes()
        self.usage: Optional[ResourceUsage] = None

    def __enter__(self) -> "ResourceMonitor":
        self._t0 = time.perf_counter()
        self._rss0 = _get_max_rss_bytes()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        t1 = time.perf_counter()
        rss1 = _get_max_rss_bytes()

        max_rss_mb = _bytes_to_mb(rss1) if rss1 is not None else None
        if rss1 is None or self._rss0 is None:
            delta_mb = None
        else:
            delta_mb = _bytes_to_mb(max(0, rss1 - self._rss0))

        self.usage = ResourceUsage(
            wall_time_sec=float(t1 - self._t0),
            max_rss_mb=max_rss_mb,
            max_rss_delta_mb=delta_mb,
        )


def _bytes_to_mb(x: int) -> float:
    """Convert bytes to MB."""
    return float(x) / (1024.0 * 1024.0)


def _get_max_rss_bytes() -> Optional[int]:
    """Return process max RSS in bytes when available."""
    if resource is None:
        return None

    try:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        val = int(getattr(ru, "ru_maxrss", 0))
    except Exception:
        return None

    if val <= 0:
        return None

    if sys.platform == "darwin":
        return val

    return val * 1024
