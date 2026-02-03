"""
Test CLI interface for RSA solver.

Why these tests:
- test_help: ensures the single CLI entry point is discoverable and stable.
- test_solve_creates_run_artifacts: validates the production pipeline creates a run folder
  with the required artifacts (config/input/solution/debug log).
"""

import json
import logging
from pathlib import Path
import unittest
import tempfile
import subprocess

logger = logging.getLogger("rsa-test")

MAIN_PATH = Path(__file__).parent.parent.joinpath("rsa.py").resolve()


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

            graph_file = tmp_path / "g.txt"
            graph_file.write_text(
                "\n".join(
                    [
                        "3 4",
                        "0 1",
                        "1 2",
                        "1 0",
                        "2 1",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            instance_file = tmp_path / "inst.json"
            instance_file.write_text(
                json.dumps(
                    {
                        "graph_file": graph_file.name,
                        "spectrum_slots": 3,
                        "demands": [
                            {"id": "d0", "source": 0, "target": 2, "width": 2},
                            {"id": "d1", "source": 0, "target": 2, "width": 1},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            runs_dir = tmp_path / "runs"
            cmd = [
                "python3",
                str(MAIN_PATH),
                "solve",
                "--input",
                str(instance_file),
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
            self.assertTrue((run_dir / "solution.json").exists())
            self.assertTrue((run_dir / instance_file.name).exists())
            self.assertTrue((run_dir / graph_file.name).exists())
