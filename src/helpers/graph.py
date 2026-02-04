"""Module for directed graph data structures and I/O."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List, Set, Tuple

from src.helpers.text_parsing import infer_index_offset, parse_two_ints, read_data_lines

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Arc:
    """Directed arc tail->head."""

    tail: int
    head: int


@dataclass(frozen=True)
class DirectedGraph:
    """Directed graph with adjacency by arc indices."""

    num_nodes: int
    arcs: Tuple[Arc, ...]
    outgoing: Tuple[Tuple[int, ...], ...]
    incoming: Tuple[Tuple[int, ...], ...]


def read_graph_txt(path: Path) -> DirectedGraph:
    """Read a graph TXT link list and return a 0-based bidirected DirectedGraph."""
    lines = read_data_lines(path)
    num_nodes, num_links = parse_two_ints(lines[0], path, ctx="header")
    if num_nodes <= 0:
        raise ValueError(f"num_nodes must be positive, got {num_nodes}.")
    if num_links < 0:
        raise ValueError(f"num_links must be non-negative, got {num_links}.")

    link_lines = lines[1:]
    if len(link_lines) != num_links:
        raise ValueError(
            f"Header says num_links={num_links}, but file has {len(link_lines)} link lines: {path}"
        )

    raw_links = [
        parse_two_ints(line, path, ctx=f"link line {i}")
        for i, line in enumerate(link_lines, start=1)
    ]
    node_ids = [u for u, _ in raw_links] + [v for _, v in raw_links]
    offset = infer_index_offset(node_ids, num_nodes, path, ctx="graph", logger=logger)
    links = [(u - offset, v - offset) for u, v in raw_links]

    arcs = _make_bidirected_arcs_from_links(links, num_nodes, path)
    outgoing, incoming = _build_adjacency(num_nodes, arcs)

    logger.debug(
        "Graph loaded: path=%s nodes=%d links=%d arcs=%d offset=%d",
        path,
        num_nodes,
        num_links,
        len(arcs),
        offset,
    )
    return DirectedGraph(
        num_nodes=num_nodes,
        arcs=tuple(arcs),
        outgoing=outgoing,
        incoming=incoming,
    )


def _make_bidirected_arcs_from_links(
    links: List[Tuple[int, int]], num_nodes: int, path: Path
) -> List[Arc]:
    """Create arcs (u->v and v->u) from a link list, avoiding duplicates."""
    seen_lines: Set[Tuple[int, int]] = set()
    seen_arcs: Set[Tuple[int, int]] = set()
    arcs: List[Arc] = []

    for i, (u, v) in enumerate(links, start=1):
        if not (0 <= u < num_nodes) or not (0 <= v < num_nodes):
            raise ValueError(f"Link out of range in {path} at line {i}: ({u}, {v})")
        if u == v:
            raise ValueError(f"Self-loops are not allowed in {path}: ({u}, {v})")
        if (u, v) in seen_lines:
            raise ValueError(f"Duplicate link line in {path}: ({u}, {v})")
        seen_lines.add((u, v))

        if (u, v) not in seen_arcs:
            arcs.append(Arc(tail=u, head=v))
            seen_arcs.add((u, v))
        if (v, u) not in seen_arcs:
            arcs.append(Arc(tail=v, head=u))
            seen_arcs.add((v, u))

    return arcs


def _build_adjacency(
    num_nodes: int, arcs: List[Arc]
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[Tuple[int, ...], ...]]:
    """Build outgoing/incoming adjacency lists by arc index."""
    outgoing: List[List[int]] = [[] for _ in range(num_nodes)]
    incoming: List[List[int]] = [[] for _ in range(num_nodes)]
    for e, arc in enumerate(arcs):
        outgoing[arc.tail].append(e)
        incoming[arc.head].append(e)
    return tuple(tuple(lst) for lst in outgoing), tuple(tuple(lst) for lst in incoming)
