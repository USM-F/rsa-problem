"""Heuristics for tightening path-link solves without changing semantics."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from src.signal_routing.instance import RsaInstance
from src.signal_routing.path_link.paths import PathCandidate

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class GreedyPathLinkIncumbent:
    """Feasible incumbent built over the current candidate-path bank."""

    spectrum_size: int
    path_choice: Dict[int, int]
    left_slot: Dict[int, int]


def build_greedy_incumbent(
    instance: RsaInstance,
    demand_paths: Tuple[Tuple[PathCandidate, ...], ...],
    *,
    log: Optional[logging.Logger] = None,
) -> Optional[GreedyPathLinkIncumbent]:
    """Build a deterministic feasible incumbent using earliest-fit placement."""
    lg = log or logger
    occupancy: Dict[int, list[tuple[int, int]]] = {}
    path_choice: Dict[int, int] = {}
    left_slot: Dict[int, int] = {}
    current_makespan = 0

    demand_order = sorted(
        range(len(instance.demands)),
        key=lambda d: (
            -int(instance.demands[d].width),
            len(demand_paths[d]),
            str(instance.demands[d].demand_id),
        ),
    )

    for d in demand_order:
        demand = instance.demands[d]
        best: tuple[int, int, int, int] | None = None

        for p_idx, path in enumerate(demand_paths[d]):
            slot = _find_earliest_slot(
                instance.spectrum_slots,
                demand.width,
                path.arc_idx,
                occupancy,
            )
            if slot is None:
                continue

            candidate = (
                max(current_makespan, slot + demand.width),
                slot,
                len(path.arc_idx),
                p_idx,
            )
            if best is None or candidate < best:
                best = candidate

        if best is None:
            lg.info(
                "Greedy incumbent unavailable: demand=%s could not be placed.",
                demand.demand_id,
            )
            return None

        _, slot, _, p_idx = best
        path_choice[d] = p_idx
        left_slot[d] = slot
        current_makespan = max(current_makespan, slot + demand.width)

        for e in demand_paths[d][p_idx].arc_idx:
            occupancy.setdefault(int(e), []).append((slot, slot + demand.width))

    lg.info("Greedy incumbent found: spectrum_size=%d", current_makespan)
    return GreedyPathLinkIncumbent(
        spectrum_size=current_makespan,
        path_choice=path_choice,
        left_slot=left_slot,
    )


def _find_earliest_slot(
    spectrum_slots: int,
    width: int,
    arc_idx: Tuple[int, ...],
    occupancy: Dict[int, list[tuple[int, int]]],
) -> Optional[int]:
    """Return the earliest feasible left slot for the given path."""
    max_left = spectrum_slots - width
    if max_left < 0:
        return None

    for left in range(max_left + 1):
        right = left + width
        if _is_slot_feasible(left, right, arc_idx, occupancy):
            return left
    return None


def _is_slot_feasible(
    left: int,
    right: int,
    arc_idx: Tuple[int, ...],
    occupancy: Dict[int, list[tuple[int, int]]],
) -> bool:
    """Check whether [left, right) is free on every arc of the path."""
    for e in arc_idx:
        for used_left, used_right in occupancy.get(int(e), []):
            if left < used_right and used_left < right:
                return False
    return True
