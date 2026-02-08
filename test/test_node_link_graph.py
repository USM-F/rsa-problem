"""Graph parser tests for bundled datasets."""

from pathlib import Path
import unittest

from src.helpers.graph import read_graph_txt

PROJECT_DATA = Path(__file__).parent / "data"
EXPERIMENTS_DATA = Path(__file__).parent.parent / "experiments" / "data"


def _arpanet_graph_path() -> Path:
    """Resolve ARPANET graph path from available data folders."""
    candidates = [
        PROJECT_DATA / "ARPANET_graph.txt",
        EXPERIMENTS_DATA / "ARPANET_graph.txt",
    ]
    for p in candidates:
        if p.exists():
            return p

    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"ARPANET_graph.txt not found. Tried: {tried}")


class TestGraphParser(unittest.TestCase):
    """Test graph parsing and validation."""

    def test_arpanet_graph_counts(self):
        """ARPANET graph must match header and contain expected reverse arcs."""
        g = read_graph_txt(_arpanet_graph_path())
        self.assertEqual(g.num_nodes, 20)
        self.assertEqual(len(g.arcs), 62)

        arc_set = {(a.tail, a.head) for a in g.arcs}
        self.assertIn((9, 15), arc_set)
        self.assertIn((15, 9), arc_set)
        self.assertIn((8, 20), arc_set)
        self.assertIn((20, 8), arc_set)
