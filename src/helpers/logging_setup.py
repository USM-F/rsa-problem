"""Logging setup based on YAML config."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from typing import Any, Dict

from omegaconf import DictConfig, OmegaConf


def setup_logging(
    run_dir: Path, cfg: DictConfig, *, config_dir: Path
) -> logging.Logger:
    """Configure logging using YAML config resolved from config_dir."""
    logging_cfg_path = _resolve_from_config_dir(
        config_dir, str(cfg.logging.config_file)
    )
    raw_cfg = OmegaConf.load(logging_cfg_path)
    cfg_dict = OmegaConf.to_container(raw_cfg, resolve=True)
    if not isinstance(cfg_dict, dict):
        raise TypeError("Logging config must be a dict-like YAML.")

    _patch_logging_config(
        cfg_dict,
        debug_log_path=run_dir / "debug.log",
        console_level=str(cfg.logging.console_level),
        file_level=str(cfg.logging.file_level),
    )
    logging.config.dictConfig(cfg_dict)
    return logging.getLogger("rsa")


def _resolve_from_config_dir(config_dir: Path, rel_or_abs: str) -> Path:
    """Resolve a path relative to config_dir if not absolute."""
    p = Path(rel_or_abs).expanduser()
    return p if p.is_absolute() else (Path(config_dir) / p).resolve()


def _patch_logging_config(
    cfg_dict: Dict[str, Any],
    *,
    debug_log_path: Path,
    console_level: str,
    file_level: str,
) -> None:
    """Patch logging config with run-specific paths and levels."""
    handlers = cfg_dict.get("handlers")
    if not isinstance(handlers, dict):
        raise TypeError("Logging config must define 'handlers' as a dict.")

    file_handler = handlers.get("file")
    console_handler = handlers.get("console")
    if not isinstance(file_handler, dict) or not isinstance(console_handler, dict):
        raise TypeError(
            "Logging config must define 'handlers.file' and 'handlers.console'."
        )

    file_handler["filename"] = str(debug_log_path)
    file_handler["level"] = file_level
    console_handler["level"] = console_level
