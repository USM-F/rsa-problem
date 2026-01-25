"""
Test CLI interface for RSA solver.
"""

import logging
from pathlib import Path
import unittest
import tempfile
import subprocess

logger = logging.getLogger("rsa-test")

MAIN_PATH = Path(__file__).parent.parent.joinpath("rsa.py").resolve()
PROJECT_DATA = Path(__file__).parent.joinpath("data")


class TestCLI(unittest.TestCase):
    """Test CLI interface functionality."""

    def test_help(self):
        """Test help command"""
        command = ["python3", MAIN_PATH, "--help"]
        result = subprocess.run(
            command, capture_output=True, text=True, cwd=Path(__file__).parent
        )
        help_output = result.stdout
        print("FFFF", help_output)
        logger.debug(help_output)
        self.assertEqual(result.returncode, 0)
        self.assertIn("RSA problem solver", help_output)
