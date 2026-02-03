"""
Graph parser tests.

Why these tests:
- validate that the provided ARPANET graph file is self-consistent with its header
  (this is essential because the mathematical core should fail fast on invalid data).
"""

from pathlib import Path
import unittest

from src.signal_routing.node_link.data.graph import read_graph_txt

PROJECT_DATA = Path(__file__).parent / "data"


class TestGraphParser(unittest.TestCase):
    """Test graph parsing and validation."""

    def test_arpanet_graph_counts(self):
        """ARPANET graph must match header and contain expected reverse arcs."""
        g = read_graph_txt(PROJECT_DATA / "ARPANET_graph.txt")
        self.assertEqual(g.num_nodes, 20)
        self.assertEqual(len(g.arcs), 62)

        arc_set = {(a.tail, a.head) for a in g.arcs}
        self.assertIn((8, 14), arc_set)
        self.assertIn((14, 8), arc_set)
        self.assertIn((19, 7), arc_set)
        self.assertIn((7, 19), arc_set)
