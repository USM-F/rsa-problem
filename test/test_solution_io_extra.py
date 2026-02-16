"""Additional tests for deterministic solution TXT serialization."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.solution_io import write_solution_txt


class TestSolutionIOExtra(unittest.TestCase):
    """Solution IO tests; why: stable artifacts are required for reproducibility and debugging."""

    def test_write_solution_txt_renders_nodes_from_arcs(self):
        """Test node reconstruction; why: users inspect node paths; expect: nodes list equals arc chain; verify: substring match."""
        sol = {
            "termination_reason": "TerminationReason.OPTIMAL",
            "objective_value": 3,
            "objective_raw_value": 3.0,
            "spectrum_size": 3,
            "demands": [
                {
                    "id": "d0",
                    "width": 2,
                    "left_slot": 0,
                    "slots": [0, 1],
                    "arcs": [(1, 2), (2, 3)],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "solution.txt"
            write_solution_txt(sol, out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("d0 width=2 left_slot=0", text)
            self.assertIn("nodes=[1 2 3]", text)
            self.assertIn("arcs=[(1->2) (2->3)]", text)

    def test_write_solution_txt_handles_missing_demands(self):
        """Test empty demands; why: infeasible/unknown terminations must serialize; expect: header only; verify: no crash and header lines exist."""
        sol = {
            "termination_reason": "TerminationReason.INFEASIBLE",
            "objective_value": None,
            "objective_raw_value": None,
            "spectrum_size": None,
            "demands": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "solution.txt"
            write_solution_txt(sol, out)
            text = out.read_text(encoding="utf-8")
            self.assertIn("termination_reason: TerminationReason.INFEASIBLE", text)
            self.assertIn("spectrum_size: None", text)
