"""Tests for run directory management helpers."""

import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from src.helpers.run_manager import build_run_paths, create_run_dir


class TestRunManagerExtra(unittest.TestCase):
    """Run manager tests; why: deterministic artifact paths simplify reproducibility and debugging."""

    def test_create_run_dir_overwrite_replaces_dir(self):
        """Test overwrite semantics; why: CI expects deterministic path; expect: dir recreated empty; verify: marker file removed."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            run_dir = create_run_dir(root, "overwrite", "tag")
            (run_dir / "marker.txt").write_text("x\n", encoding="utf-8")

            run_dir2 = create_run_dir(root, "overwrite", "tag")
            self.assertEqual(run_dir2, run_dir)
            self.assertFalse((run_dir2 / "marker.txt").exists())

    def test_create_run_dir_new_allocates_unique(self):
        """Test uniqueness for mode=new; why: prevents artifact collisions; expect: different directories; verify: paths differ and exist."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            d1 = create_run_dir(root, "new", "t")
            d2 = create_run_dir(root, "new", "t")
            self.assertNotEqual(d1, d2)
            self.assertTrue(d1.exists())
            self.assertTrue(d2.exists())

    def test_build_run_paths_creates_expected_files(self):
        """Test path layout; why: downstream pipeline relies on fixed names; expect: correct filenames; verify: suffixes match."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = OmegaConf.create(
                {
                    "run": {
                        "root_dir": str(Path(tmp) / "runs"),
                        "mode": "overwrite",
                        "tag": "node_link",
                    }
                }
            )
            paths = build_run_paths(cfg)
            self.assertTrue(paths.run_dir.exists())
            self.assertEqual(paths.config_file.name, "config.yaml")
            self.assertEqual(paths.solution_file.name, "solution.txt")
            self.assertEqual(paths.debug_log_file.name, "debug.log")
            self.assertEqual(paths.graph_png_file.name, "graph.png")
            self.assertEqual(paths.spectrum_png_file.name, "spectrum.png")
