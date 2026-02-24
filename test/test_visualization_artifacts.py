"""Tests for visualization artifact creation."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.instance_io import load_instance
from src.visualization.spectrum import plot_spectrum_usage_png

_NETWORK_PLOT_AVAILABLE = True
try:
    from src.visualization.network import plot_solution_graph_png
except ModuleNotFoundError as exc:
    if exc.name == "networkx":
        _NETWORK_PLOT_AVAILABLE = False
        plot_solution_graph_png = None
    else:
        raise


class TestVisualizationArtifactsExtra(unittest.TestCase):
    """Visualization tests; why: production pipeline asserts artifact files exist when enabled."""

    def test_plot_graph_and_spectrum_files_created(self):
        """Test file creation; why: run_solve fails if missing; expect: png files exist; verify: path.exists()."""
        if not _NETWORK_PLOT_AVAILABLE:
            self.skipTest(
                "networkx is not installed, graph visualization is unavailable."
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            graph_file = tmp_path / "g_graph.txt"
            graph_file.write_text("3 2\n1 2\n2 3\n", encoding="utf-8")
            request_file = tmp_path / "g_1_5.txt"
            request_file.write_text("1 5\n1 3 2\n", encoding="utf-8")
            instance, _ = load_instance(request_file, graph_file)

            solution = {
                "termination_reason": "TerminationReason.OPTIMAL",
                "objective_value": 3,
                "objective_raw_value": 3.0,
                "spectrum_size": 3,
                "demands": [
                    {
                        "id": "d0",
                        "source": 1,
                        "target": 3,
                        "width": 2,
                        "left_slot": 0,
                        "slots": [0, 1],
                        "arcs": [(1, 2), (2, 3)],
                    }
                ],
            }

            graph_png = tmp_path / "graph.png"
            spectrum_png = tmp_path / "spectrum.png"
            plot_solution_graph_png(instance, solution, graph_png)
            plot_spectrum_usage_png(instance, solution, spectrum_png)

            self.assertTrue(graph_png.exists())
            self.assertTrue(spectrum_png.exists())

    def test_plot_spectrum_empty_solution_is_rejected(self):
        """Test empty solution behavior; why: failed/infeasible runs must not produce artifacts; expect: ValueError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            graph_file = tmp_path / "g_graph.txt"
            graph_file.write_text("3 2\n1 2\n2 3\n", encoding="utf-8")
            request_file = tmp_path / "g_1_5.txt"
            request_file.write_text("1 5\n1 3 2\n", encoding="utf-8")
            instance, _ = load_instance(request_file, graph_file)

            solution = {
                "termination_reason": "TerminationReason.INFEASIBLE",
                "objective_value": None,
                "objective_raw_value": None,
                "spectrum_size": None,
                "demands": [],
            }

            spectrum_png = tmp_path / "spectrum.png"
            with self.assertRaises(ValueError):
                plot_spectrum_usage_png(instance, solution, spectrum_png)
            self.assertFalse(spectrum_png.exists())
