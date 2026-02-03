"""RSA instance data definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from src.signal_routing.node_link.data.graph import DirectedGraph


@dataclass(frozen=True)
class Demand:
    """RSA demand definition."""

    demand_id: str
    source: int
    target: int
    width: int


@dataclass(frozen=True)
class RsaInstance:
    """Complete RSA instance."""

    graph: DirectedGraph
    spectrum_slots: int
    demands: Tuple[Demand, ...]
