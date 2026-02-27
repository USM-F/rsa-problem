"""Tests for all-simple-paths generator and JSON IO helpers."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.graph import Arc, DirectedGraph
from src.path_generators.all_simple_paths import generate_all_simple_paths
from src.path_generators.paths_json import (
    load_paths_as_arcs_map,
    load_paths_as_nodes_map,
    save_paths_json,
)


def _build_graph(num_nodes: int, arcs):
    outgoing = [[] for _ in range(num_nodes + 1)]
    incoming = [[] for _ in range(num_nodes + 1)]
    arc_objs = []
    for e, (u, v) in enumerate(arcs):
        arc_objs.append(Arc(tail=u, head=v))
        outgoing[u].append(e)
        incoming[v].append(e)
    return DirectedGraph(
        num_nodes=num_nodes,
        arcs=tuple(arc_objs),
        outgoing=tuple(tuple(x) for x in outgoing),
        incoming=tuple(tuple(x) for x in incoming),
    )


class TestAllSimplePaths(unittest.TestCase):
    def test_generate_all_simple_paths_basic(self):
        g = _build_graph(
            4,
            arcs=[
                (1, 2),
                (1, 3),
                (2, 4),
                (3, 4),
                (2, 3),
            ],
        )
        paths = generate_all_simple_paths(g, 1, 4)
        nodes = [list(p.nodes) for p in paths]
        self.assertEqual(nodes, [[1, 2, 3, 4], [1, 2, 4], [1, 3, 4]])

    def test_generate_all_simple_paths_max_paths(self):
        g = _build_graph(
            4,
            arcs=[
                (1, 2),
                (1, 3),
                (2, 4),
                (3, 4),
                (2, 3),
            ],
        )
        paths = generate_all_simple_paths(g, 1, 4, max_paths=2)
        self.assertEqual([list(p.nodes) for p in paths], [[1, 2, 3, 4], [1, 2, 4]])

    def test_generate_all_simple_paths_no_path(self):
        g = _build_graph(4, arcs=[(1, 2), (2, 3)])
        paths = generate_all_simple_paths(g, 1, 4)
        self.assertEqual(paths, [])


class TestPathsJsonRoundTrip(unittest.TestCase):
    def test_save_and_load_paths_json(self):
        payload = {
            "d0": {
                "source": 1,
                "target": 4,
                "paths": [
                    {"nodes": [1, 2, 4], "arcs": [[1, 2], [2, 4]]},
                    {"nodes": [1, 3, 4], "arcs": [[1, 3], [3, 4]]},
                ],
            }
        }

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "paths.json"
            save_paths_json(payload, p)

            nodes_map = load_paths_as_nodes_map(p)
            arcs_map = load_paths_as_arcs_map(p)

            self.assertEqual(nodes_map["d0"], [[1, 2, 4], [1, 3, 4]])
            self.assertEqual(arcs_map["d0"][0], [(1, 2), (2, 4)])
            self.assertEqual(arcs_map["d0"][1], [(1, 3), (3, 4)])
