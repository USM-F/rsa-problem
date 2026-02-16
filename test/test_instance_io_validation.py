"""Tests for instance IO and validation rules."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.instance_io import load_instance_request_txt


class TestInstanceIOValidationExtra(unittest.TestCase):
    """Tests for request+graph loading; why: instance validation must fail fast before model build."""

    def test_load_instance_request_txt_rejects_width_exceeds_slots(self):
        """Test demand width upper bound; why: l[d] bounds and feasibility depend on it; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            graph = base / "G_graph.txt"
            graph.write_text("2 1\n1 2\n", encoding="utf-8")

            req = base / "G_1_3.txt"
            req.write_text("1 3\n1 2 4\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                load_instance_request_txt(req, graph)

    def test_load_instance_request_txt_rejects_source_equals_target(self):
        """Test invalid demand endpoints; why: routing constraints assume s!=t; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            graph = base / "G_graph.txt"
            graph.write_text("2 1\n1 2\n", encoding="utf-8")

            req = base / "G_1_3.txt"
            req.write_text("1 3\n1 1 1\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                load_instance_request_txt(req, graph)
