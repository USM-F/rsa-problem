"""
Test CLI interface for RSA solver.
"""


import logging
from pathlib import Path
from unittest import TestCase
import tempfile

from .utils import capture_stdout, cli_out_log


logger = logging.getLogger(__name__)

MAIN_PATH = Path(__file__).parent.parent.parent.joinpath("project.py").resolve()
PROJECT_DATA = Path(__file__).parent.joinpath("data")

class TestCLI(unittest.TestCase):
    """Test CLI interface functionality."""
    
    def test_help(self):
        """Test help command"""
        command = ["python", MAIN_PATH, "--help"]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            cwd=os.path.dirname(__file__)
        )
        help_output = result.stdout
        logger.debug(help_output)
        self.assertEqual(result.returncode, 0)
        self.assertIn("RSA problem solver", help_output)
