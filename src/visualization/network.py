"""Graph visualization for RSA solutions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch

from src.helpers.demand_sorting import sort_demands
from src.signal_routing.instance import RsaInstance

logger = logging.getLogger("rsa")


def plot_solution_graph_png(
    instance: RsaInstance, solution: Dict[str, Any], path: Path
) -> None:
    """Plot the network and highlight per-demand used arcs with different colors."""
    demands_raw = solution.get("demands", [])
    if not demands_raw:
        raise ValueError("No demands in solution; refusing to generate graph artifact.")

    g = nx.DiGraph()
    g.add_nodes_from(range(1, instance.graph.num_nodes + 1))
    for arc in instance.graph.arcs:
        g.add_edge(arc.tail, arc.head)

    demands = sort_demands(demands_raw)
    demand_edges: List[List[Tuple[int, int]]] = [
        [tuple(a) for a in d.get("arcs", [])] for d in demands
    ]

    edge_to_demands: Dict[Tuple[int, int], List[int]] = {}
    for i, edges in enumerate(demand_edges):
        for e in edges:
            edge_to_demands.setdefault(e, []).append(i)

    pos = nx.spring_layout(g, seed=0)
    cmap = plt.get_cmap("tab20")

    plt.figure(figsize=(10, 7))
    nx.draw_networkx_nodes(g, pos, node_size=450)
    nx.draw_networkx_labels(g, pos)
    nx.draw_networkx_edges(
        g, pos, edge_color="#BBBBBB", arrows=True, width=1.0, alpha=0.6
    )

    legend: List[Patch] = []
    for i, d in enumerate(demands):
        color = cmap(i % 20)
        edges = demand_edges[i]
        if not edges:
            continue

        legend.append(Patch(color=color, label=str(d.get("id"))))

        for u, v in edges:
            owners = edge_to_demands.get((u, v), [i])
            rad = _edge_rad(i, owners)
            nx.draw_networkx_edges(
                g,
                pos,
                edgelist=[(u, v)],
                edge_color=[color],
                arrows=True,
                width=2.8,
                alpha=0.9,
                connectionstyle=f"arc3,rad={rad}",
            )

    if legend:
        plt.legend(
            handles=legend,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            title="Demands",
        )

    plt.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    logger.debug("Saved graph visualization: path=%s demands=%d", path, len(demands))


def _edge_rad(demand_idx: int, owners: List[int]) -> float:
    """Compute curvature for multiple colored paths on the same directed edge."""
    if len(owners) <= 1:
        return 0.0

    owners_sorted = sorted(set(owners))
    try:
        k = owners_sorted.index(demand_idx)
    except ValueError:
        k = 0

    max_rad = 0.35
    if len(owners_sorted) == 2:
        return -max_rad if k == 0 else max_rad

    step = (2.0 * max_rad) / float(len(owners_sorted) - 1)
    return -max_rad + step * float(k)
