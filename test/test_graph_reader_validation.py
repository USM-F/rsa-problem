"""Validation tests for graph TXT reader."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.graph import read_graph_txt


class TestGraphReaderValidationExtra(unittest.TestCase):
    """Tests for graph validation; why: invalid graphs create invalid MILP indices and misleading infeasibilities."""

    def test_duplicate_link_line_raises(self):
        """Test duplicate link line rejection; why: duplicates hide data bugs; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g.txt"
            p.write_text(
                "\n".join(
                    [
                        "3 2",
                        "1 2",
                        "1 2",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_graph_txt(p)

    def test_self_loop_raises(self):
        """Test self-loop rejection; why: self-loops break RSA assumptions; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g.txt"
            p.write_text(
                "\n".join(
                    [
                        "3 1",
                        "2 2",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_graph_txt(p)

    def test_out_of_range_node_raises(self):
        """Test node id range checks; why: prevents invalid adjacency indexing; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g.txt"
            p.write_text(
                "\n".join(
                    [
                        "3 1",
                        "1 4",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_graph_txt(p)

    def test_reverse_duplicate_link_is_tolerated_but_does_not_duplicate_arcs(self):
        """Test (u,v) + (v,u) lines; why: some datasets may contain both; expect: no duplicate arcs; verify: arc set size."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g.txt"
            p.write_text(
                "\n".join(
                    [
                        "2 2",
                        "1 2",
                        "2 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            g = read_graph_txt(p)
            arc_set = {(a.tail, a.head) for a in g.arcs}
            self.assertEqual(len(arc_set), 2)
            self.assertIn((1, 2), arc_set)
            self.assertIn((2, 1), arc_set)
