"""Instance readers for RSA request TXT inputs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from src.helpers.graph import DirectedGraph, read_graph_txt
from src.helpers.text_parsing import (
    infer_index_offset,
    parse_three_ints,
    parse_two_ints,
    read_data_lines,
)
from src.signal_routing.node_link.data.instance import Demand, RsaInstance

logger = logging.getLogger(__name__)


def load_instance(
    request_path: Path, graph_path: Optional[Path] = None
) -> Tuple[RsaInstance, Path]:
    """Load RSA instance from request TXT + graph TXT and return (instance, resolved_graph_path)."""
    request_path = Path(request_path).expanduser().resolve()
    if not request_path.exists():
        raise FileNotFoundError(f"Request file not found: {request_path}")

    resolved_graph = (
        Path(graph_path).expanduser().resolve()
        if graph_path is not None
        else infer_graph_path_from_request(request_path)
    )
    return load_instance_request_txt(request_path, resolved_graph)


def load_instance_request_txt(
    request_path: Path, graph_path: Path
) -> Tuple[RsaInstance, Path]:
    """Load RSA instance from request TXT + graph TXT and return (instance, graph_path)."""
    graph_path = Path(graph_path).expanduser().resolve()
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph file not found: {graph_path}")

    graph = read_graph_txt(graph_path)
    lines = read_data_lines(request_path)

    num_demands, spectrum_slots = parse_two_ints(lines[0], request_path, ctx="header")
    if num_demands <= 0:
        raise ValueError(f"num_demands must be positive, got {num_demands}.")
    if spectrum_slots <= 0:
        raise ValueError(f"spectrum_slots must be positive, got {spectrum_slots}.")

    demand_lines = lines[1:]
    if len(demand_lines) != num_demands:
        raise ValueError(
            f"Header says num_demands={num_demands}, but file has {len(demand_lines)} demand lines: {request_path}"
        )

    raw_demands = [
        parse_three_ints(line, request_path, ctx=f"demand line {i}")
        for i, line in enumerate(demand_lines, start=1)
    ]
    node_ids = [s for s, _, _ in raw_demands] + [t for _, t, _ in raw_demands]
    offset = infer_index_offset(
        node_ids, graph.num_nodes, request_path, ctx="request", logger=logger
    )

    demands = _build_demands(raw_demands, offset, graph, spectrum_slots, request_path)
    logger.debug(
        "Instance loaded: request=%s demands=%d slots=%d graph=%s offset=%d",
        request_path,
        len(demands),
        spectrum_slots,
        graph_path,
        offset,
    )
    return (
        RsaInstance(graph=graph, spectrum_slots=spectrum_slots, demands=tuple(demands)),
        graph_path,
    )


def infer_graph_path_from_request(request_path: Path) -> Path:
    """Infer graph path using '<name>_<demands>_<slots>.txt' naming convention."""
    name = _infer_graph_name(request_path)
    candidates = [
        request_path.parent / f"{name}_graph.txt",
        request_path.parent.parent / f"{name}_graph.txt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()

    tried = ", ".join(str(p.resolve()) for p in candidates)
    raise FileNotFoundError(
        f"Unable to infer graph file for request {request_path}. Tried: {tried}. "
        "Pass --graph or io.graph_path to specify it explicitly."
    )


def _infer_graph_name(request_path: Path) -> str:
    """Infer base graph name from request file name."""
    parts = request_path.stem.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(
            f"Request file name must follow '<name>_<demands>_<slots>.txt': {request_path.name}"
        )
    return parts[0]


def _build_demands(
    raw_demands: List[Tuple[int, int, int]],
    offset: int,
    graph: DirectedGraph,
    spectrum_slots: int,
    path: Path,
) -> List[Demand]:
    """Validate and build Demand objects."""
    demands: List[Demand] = []
    for i, (s_raw, t_raw, width) in enumerate(raw_demands):
        source = s_raw - offset
        target = t_raw - offset

        if not (0 <= source < graph.num_nodes) or not (0 <= target < graph.num_nodes):
            raise ValueError(
                f"Demand[{i}] has node out of range: {s_raw}->{t_raw} (offset={offset}, num_nodes={graph.num_nodes})"
            )
        if source == target:
            raise ValueError(f"Demand[{i}] has source==target: {source}")
        if width <= 0:
            raise ValueError(f"Demand[{i}] width must be positive, got {width}")
        if width > spectrum_slots:
            raise ValueError(
                f"Demand[{i}] width={width} exceeds spectrum_slots={spectrum_slots}"
            )

        demands.append(
            Demand(demand_id=f"d{i}", source=source, target=target, width=width)
        )
    return demands
