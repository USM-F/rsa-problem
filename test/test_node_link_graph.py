"""Graph and instance parser tests for bundled test datasets."""

from __future__ import annotations

import logging
from pathlib import Path
import unittest

from src.helpers.graph import read_graph_txt
from src.helpers.instance_io import load_instance_request_txt

logger = logging.getLogger("rsa-test")

PROJECT_DATA = Path(__file__).parent / "data"
REQUESTS_DATA = PROJECT_DATA / "request_data"


def _required_file(path: Path) -> Path:
    """Return path if it exists, otherwise fail fast."""
    p = path.resolve()
    if p.exists():
        return p
    raise FileNotFoundError(f"Required test file not found: {p}")


def _test_graph_big_path() -> Path:
    """Resolve test_graph_big.txt path."""
    return _required_file(PROJECT_DATA / "test_graph_big.txt")


def _test_request_path() -> Path:
    """Resolve request_data/test_2_10.txt path."""
    return _required_file(REQUESTS_DATA / "test_2_10.txt")


class TestGraphParser(unittest.TestCase):
    """Test graph parsing and basic instance loading on stable test inputs."""

    def test_test_graph_big_counts_and_arcs(self):
        """test_graph_big must match header and produce bidirected arcs."""
        graph_path = _test_graph_big_path()
        logger.info("Loading graph: %s", graph_path)

        g = read_graph_txt(graph_path)

        self.assertEqual(g.num_nodes, 15)
        self.assertEqual(len(g.arcs), 30)

        arc_set = {(a.tail, a.head) for a in g.arcs}
        self.assertEqual(len(arc_set), 30)

        self.assertIn((1, 2), arc_set)
        self.assertIn((2, 1), arc_set)
        self.assertIn((15, 1), arc_set)
        self.assertIn((1, 15), arc_set)
        self.assertIn((10, 11), arc_set)
        self.assertIn((11, 10), arc_set)

    def test_test_instance_loads_from_files(self):
        """Request+graph test inputs must load into a valid instance."""
        request_path = _test_request_path()
        graph_path = _test_graph_big_path()
        logger.info("Loading instance: request=%s graph=%s", request_path, graph_path)

        instance, resolved_graph_path = load_instance_request_txt(
            request_path, graph_path
        )

        self.assertEqual(resolved_graph_path.resolve(), graph_path.resolve())
        self.assertEqual(instance.spectrum_slots, 10)
        self.assertEqual(len(instance.demands), 2)

        d0, d1 = instance.demands
        self.assertEqual((d0.source, d0.target, d0.width), (1, 3, 2))
        self.assertEqual((d1.source, d1.target, d1.width), (2, 5, 1))
        self.assertTrue(1 <= d0.source <= instance.graph.num_nodes)
        self.assertTrue(1 <= d1.target <= instance.graph.num_nodes)
