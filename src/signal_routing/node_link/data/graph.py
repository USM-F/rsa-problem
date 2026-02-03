"""Module for directed graph data structures and I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Tuple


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
    """Read directed graph from a simple TXT format."""
    lines = [
        ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if not lines:
        raise ValueError(f"Empty graph file: {path}")

    header = lines[0].split()
    if len(header) != 2:
        raise ValueError(f"Invalid header in graph file: {path} (expected 'n m').")

    num_nodes, num_arcs = (int(header[0]), int(header[1]))
    if num_nodes <= 0:
        raise ValueError(f"num_nodes must be positive, got {num_nodes}.")
    if num_arcs < 0:
        raise ValueError(f"num_arcs must be non-negative, got {num_arcs}.")

    arc_lines = lines[1:]
    if len(arc_lines) != num_arcs:
        raise ValueError(
            f"Header says num_arcs={num_arcs}, but file has {len(arc_lines)} arc lines: {path}"
        )

    arcs: List[Arc] = []
    seen: Set[Tuple[int, int]] = set()
    for i, line in enumerate(arc_lines, start=1):
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Invalid arc line {i} in {path}: {line!r}")
        tail, head = int(parts[0]), int(parts[1])
        if not (0 <= tail < num_nodes) or not (0 <= head < num_nodes):
            raise ValueError(f"Arc out of range in {path}: ({tail}, {head})")
        if tail == head:
            raise ValueError(f"Self-loops are not allowed in {path}: ({tail}, {head})")
        if (tail, head) in seen:
            raise ValueError(f"Duplicate arc in {path}: ({tail}, {head})")
        seen.add((tail, head))
        arcs.append(Arc(tail=tail, head=head))

    outgoing: List[List[int]] = [[] for _ in range(num_nodes)]
    incoming: List[List[int]] = [[] for _ in range(num_nodes)]
    for e, arc in enumerate(arcs):
        outgoing[arc.tail].append(e)
        incoming[arc.head].append(e)

    return DirectedGraph(
        num_nodes=num_nodes,
        arcs=tuple(arcs),
        outgoing=tuple(tuple(lst) for lst in outgoing),
        incoming=tuple(tuple(lst) for lst in incoming),
    )
