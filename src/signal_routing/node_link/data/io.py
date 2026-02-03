from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.signal_routing.node_link.data.graph import DirectedGraph, read_graph_txt
from src.signal_routing.node_link.data.instance import Demand, RsaInstance


def load_instance_json(path: Path) -> Tuple[RsaInstance, Path]:
    """Load RSA instance from JSON and return (instance, resolved_graph_path)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Instance JSON must be an object.")

    graph_file = _require_str(raw, "graph_file")
    graph_path = (path.parent / graph_file).resolve()
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph file not found: {graph_path}")

    graph = read_graph_txt(graph_path)
    spectrum_slots = _require_int(raw, "spectrum_slots")
    if spectrum_slots <= 0:
        raise ValueError(f"spectrum_slots must be positive, got {spectrum_slots}.")

    demands_raw = raw.get("demands")
    if not isinstance(demands_raw, list) or not demands_raw:
        raise ValueError("demands must be a non-empty list.")

    demands = _parse_demands(demands_raw, graph, spectrum_slots)
    return RsaInstance(
        graph=graph, spectrum_slots=spectrum_slots, demands=tuple(demands)
    ), graph_path


def _parse_demands(
    demands_raw: List[Any], graph: DirectedGraph, spectrum_slots: int
) -> List[Demand]:
    """Validate and parse demands."""
    seen_ids = set()
    demands: List[Demand] = []
    for i, item in enumerate(demands_raw):
        if not isinstance(item, dict):
            raise ValueError(f"demand[{i}] must be an object.")
        demand_id = _require_str(item, "id")
        if demand_id in seen_ids:
            raise ValueError(f"Duplicate demand id: {demand_id}")
        seen_ids.add(demand_id)

        source = _require_int(item, "source")
        target = _require_int(item, "target")
        width = _require_int(item, "width")

        if not (0 <= source < graph.num_nodes) or not (0 <= target < graph.num_nodes):
            raise ValueError(
                f"Demand {demand_id} has node out of range: {source}->{target}"
            )
        if source == target:
            raise ValueError(f"Demand {demand_id} has source==target: {source}")
        if width <= 0:
            raise ValueError(f"Demand {demand_id} width must be positive, got {width}")
        if width > spectrum_slots:
            raise ValueError(
                f"Demand {demand_id} width={width} exceeds spectrum_slots={spectrum_slots}"
            )

        demands.append(
            Demand(demand_id=demand_id, source=source, target=target, width=width)
        )
    return demands


def _require_str(obj: Dict[str, Any], key: str) -> str:
    """Read required string field."""
    val = obj.get(key)
    if not isinstance(val, str) or not val:
        raise ValueError(f"Field {key!r} must be a non-empty string.")
    return val


def _require_int(obj: Dict[str, Any], key: str) -> int:
    """Read required int field."""
    val = obj.get(key)
    if not isinstance(val, int):
        raise ValueError(f"Field {key!r} must be an int.")
    return val
