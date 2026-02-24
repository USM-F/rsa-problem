"""End-to-end tests for the production pipeline (run_solve)."""

import tempfile
import unittest
from pathlib import Path

_RUN_SOLVE_AVAILABLE = True
try:
    from src.signal_routing.routing import run_solve
except ModuleNotFoundError as exc:
    if exc.name == "networkx":
        _RUN_SOLVE_AVAILABLE = False
        run_solve = None
    else:
        raise

TEST_CONFIG_DIR = Path(__file__).parent / "test_config"


@unittest.skipUnless(
    _RUN_SOLVE_AVAILABLE, "networkx is required to import the production pipeline."
)
class TestPipelineEndToEndExtra(unittest.TestCase):
    """Pipeline E2E tests; why: ensures config->IO->model->solve->artifacts integration stays working."""

    def test_run_solve_creates_core_artifacts(self):
        """Test pipeline artifacts; why: reproducible runs need config/log/solution; expect: return 0 and files exist; verify: path checks and solution header."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            graph_file = tmp_path / "g_graph.txt"
            graph_file.write_text("3 2\n1 2\n2 3\n", encoding="utf-8")

            request_file = tmp_path / "g_2_3.txt"
            request_file.write_text("2 3\n1 3 2\n1 3 1\n", encoding="utf-8")

            runs_dir = tmp_path / "runs"

            overrides = [
                f"io.requests_dir={tmp_path.resolve()}",
                f"io.request_name={request_file.name}",
                f"io.graphs_dir={tmp_path.resolve()}",
                f"io.graph_name={graph_file.name}",
                f"run.root_dir={runs_dir.resolve()}",
                "run.mode=overwrite",
                "run.enable_visualization=false",
                "run.copy_inputs=true",
                "solver.type=CP_SAT",
                "solver.time_limit_sec=5.0",
                "solver.threads=1",
                "solver.relative_gap=0.0",
                "solver.random_seed=0",
                "solver.enable_output=false",
            ]

            code = run_solve(
                overrides=overrides,
                config_dir=TEST_CONFIG_DIR,
                config_name="test_node_link_config",
            )
            self.assertEqual(code, 0)

            run_dir = runs_dir / "node_link"
            self.assertTrue(run_dir.exists())
            self.assertTrue((run_dir / "config.yaml").exists())
            self.assertTrue((run_dir / "debug.log").exists())
            self.assertTrue((run_dir / "solution.txt").exists())
            self.assertTrue((run_dir / request_file.name).exists())
            self.assertTrue((run_dir / graph_file.name).exists())

            sol_text = (run_dir / "solution.txt").read_text(encoding="utf-8")
            self.assertIn("termination_reason:", sol_text)
            self.assertIn("objective_value:", sol_text)
            self.assertIn("spectrum_size:", sol_text)
