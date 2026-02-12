"""CLI surface tests for rsa.py entry point."""

from pathlib import Path
import subprocess
import tempfile
import unittest

MAIN_PATH = Path(__file__).parent.parent.joinpath("rsa.py").resolve()
CONFIG_DIR = Path(__file__).parent.parent.joinpath("test", "test_config").resolve()


class TestCLI(unittest.TestCase):
    """CLI smoke tests for stable discovery and help screens."""

    def test_help(self):
        """Test global --help; why: ensures entry point is discoverable; expect: exit=0 and banner text; verify: stdout contains program name."""
        cmd = ["python3", str(MAIN_PATH), "--help"]
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=Path(__file__).parent
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("RSA problem solver", result.stdout)

    def test_solve_node_link_help_without_config(self):
        """Test solve-node-link --help without config; why: config is optional; expect: exit=0 and option names; verify: stdout includes flags."""
        cmd = [
            "python3",
            str(MAIN_PATH),
            "solve-node-link",
            "--help",
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=Path(__file__).parent
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("solve-node-link", result.stdout)
        self.assertIn("--requests-dir", result.stdout)
        self.assertIn("--graphs-dir", result.stdout)
        self.assertIn("--request-name", result.stdout)
        self.assertIn("--graph-name", result.stdout)
        self.assertIn("--solver-type", result.stdout)
        self.assertIn("--time-limit-sec", result.stdout)
        self.assertIn("--threads", result.stdout)

    def test_solve_node_link_help_with_config(self):
        """Test solve-node-link --help with config flags present; why: backward compatibility; expect: exit=0; verify: stdout contains --config-dir."""
        cmd = [
            "python3",
            str(MAIN_PATH),
            "--config-dir",
            str(CONFIG_DIR),
            "solve-node-link",
            "--help",
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=Path(__file__).parent
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--config-dir", result.stdout)
