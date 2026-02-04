"""
Test CLI interface for RSA solver.

Why these tests:
- test_help: ensures the single CLI entry point is discoverable and stable.
- test_solve_creates_run_artifacts: validates the production pipeline creates a run folder
  with the required artifacts (config/input/solution/debug log).
"""

import logging
from pathlib import Path
import unittest
import tempfile
import subprocess

logger = logging.getLogger("rsa-test")

MAIN_PATH = Path(__file__).parent.parent.joinpath("rsa.py").resolve()
CONFIG_DIR = (
    Path(__file__).parent.parent.joinpath("src", "config", "node_link").resolve()
)


class TestCLI(unittest.TestCase):
    """Test CLI interface functionality."""

    def test_help(self):
        """Help must work for the only public entry point."""
        command = ["python3", str(MAIN_PATH), "--help"]
        result = subprocess.run(
            command, capture_output=True, text=True, cwd=Path(__file__).parent
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("RSA problem solver", result.stdout)

    def test_solve_creates_run_artifacts(self):
        """Solve must create run artifacts deterministically in overwrite mode."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            data_dir = tmp_path / "data"
            req_dir = data_dir / "request_data"
            req_dir.mkdir(parents=True, exist_ok=True)

            graph_name = "g_graph.txt"
            request_name = "g_2_3.txt"

            graph_file = data_dir / graph_name
            graph_file.write_text(
                "\n".join(
                    [
                        "3 2",
                        "0 1",
                        "1 2",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            request_file = req_dir / request_name
            request_file.write_text(
                "\n".join(
                    [
                        "2 3",
                        "0 2 2",
                        "0 2 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            runs_dir = tmp_path / "runs"
            cmd = [
                "python3",
                str(MAIN_PATH),
                "--config-dir",
                str(CONFIG_DIR),
                "solve-node-link",
                "--data-dir",
                str(data_dir),
                "--graph-name",
                graph_name,
                "--request-name",
                request_name,
                "--runs-dir",
                str(runs_dir),
                "--run-mode",
                "overwrite",
                "--solver-type",
                "CP_SAT",
                "--time-limit-sec",
                "5",
                "--threads",
                "1",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            run_dir = runs_dir / "node_link"
            self.assertTrue(run_dir.exists())

            self.assertTrue((run_dir / "config.yaml").exists())
            self.assertTrue((run_dir / "debug.log").exists())
            self.assertTrue((run_dir / "solution.txt").exists())
            self.assertTrue((run_dir / request_file.name).exists())
            self.assertTrue((run_dir / graph_file.name).exists())
