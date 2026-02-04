"""Spectrum usage visualization for RSA solutions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.signal_routing.node_link.data.instance import RsaInstance

logger = logging.getLogger(__name__)


def plot_spectrum_usage_png(
    instance: RsaInstance, solution: Dict[str, Any], path: Path
) -> None:
    """Plot left-slot allocations as horizontal bars with per-demand colors."""
    demands = solution.get("demands", [])
    if not demands:
        _plot_empty(instance, solution, path)
        return

    cmap = plt.get_cmap("tab20")

    labels: List[str] = []
    lefts: List[int] = []
    widths: List[int] = []
    colors: List[Any] = []

    for i, d in enumerate(demands):
        labels.append(str(d.get("id")))
        lefts.append(int(d.get("left_slot", 0)))
        widths.append(int(d.get("width", 0)))
        colors.append(cmap(i % 20))

    y = list(range(len(labels)))

    plt.figure(figsize=(10, max(3, 0.35 * len(labels) + 1)))
    plt.barh(y=y, width=widths, left=lefts, height=0.6, color=colors)
    plt.yticks(y, labels)
    plt.xlabel("Frequency slot index")
    plt.ylabel("Demand")
    plt.xlim(0, instance.spectrum_slots)
    plt.grid(axis="x", linestyle="--", alpha=0.35)

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.debug("Saved spectrum visualization: path=%s demands=%d", path, len(labels))


def _plot_empty(instance: RsaInstance, solution: Dict[str, Any], path: Path) -> None:
    """Save a deterministic placeholder spectrum plot."""
    reason = str(solution.get("termination_reason"))
    plt.figure(figsize=(10, 3))
    plt.title(f"No spectrum allocations (termination: {reason})")
    plt.xlabel("Frequency slot index")
    plt.xlim(0, instance.spectrum_slots)
    plt.yticks([])
    plt.grid(axis="x", linestyle="--", alpha=0.35)

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.debug("Saved empty spectrum visualization: path=%s", path)
