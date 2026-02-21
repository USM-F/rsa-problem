"""Tests for Hydra config loader utilities."""

import tempfile
import unittest
from pathlib import Path

from src.helpers.config_loader import load_node_link_config

TEST_CONFIG_DIR = Path(__file__).parent / "test_config"


class TestConfigLoaderExtra(unittest.TestCase):
    """Config loader tests; why: config resolution is part of the production pipeline and must fail fast with clear errors."""

    def test_load_config_from_dir_accepts_yaml_extension(self):
        """Test .yaml suffix normalization; why: user may pass config.yaml; expect: config loads; verify: required keys exist."""
        cfg = load_node_link_config(
            overrides=[],
            config_dir=TEST_CONFIG_DIR,
            config_name="test_node_link_config.yaml",
        )
        self.assertTrue(hasattr(cfg, "solver"))
        self.assertTrue(hasattr(cfg, "model"))
        self.assertTrue(hasattr(cfg, "run"))
        self.assertTrue(hasattr(cfg, "io"))

    def test_load_path_link_config_from_dir_accepts_yaml_extension(self):
        """Test path-link config load; why: both formulations must load; expect: config loads; verify: solver.model and model.path_link exist."""
        cfg = load_node_link_config(
            overrides=[],
            config_dir=TEST_CONFIG_DIR,
            config_name="test_path_link_config.yaml",
        )
        self.assertTrue(hasattr(cfg, "solver"))
        self.assertEqual(str(cfg.solver.model), "path_link")
        self.assertTrue(hasattr(cfg, "model"))
        self.assertTrue(hasattr(cfg.model, "path_link"))
        self.assertEqual(str(cfg.model.path_link.generator), "shortest")

    def test_load_config_missing_dir_raises(self):
        """Test missing config dir; why: pipeline should stop immediately; expect: FileNotFoundError; verify: assertRaises."""
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "no_such_dir"
            with self.assertRaises(FileNotFoundError):
                load_node_link_config(
                    overrides=[], config_dir=missing, config_name="config"
                )
