"""Logging setup based on YAML config."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf

_RSA_LOGGER_NAME = "rsa"


def setup_logging(
    run_dir: Path, cfg: DictConfig, *, base_dir: Optional[Path]
) -> logging.Logger:
    """Configure logging using YAML config resolved from base_dir, with a safe fallback."""
    base = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd()

    cfg_file = _read_optional_str(cfg, "logging.config_file")
    console_level = _read_optional_str(cfg, "logging.console_level") or "INFO"
    file_level = _read_optional_str(cfg, "logging.file_level") or "DEBUG"

    cfg_dict: Dict[str, Any]
    if cfg_file:
        logging_cfg_path = _resolve_from_base(base, cfg_file)
        if logging_cfg_path.exists():
            raw_cfg = OmegaConf.load(logging_cfg_path)
            as_container = OmegaConf.to_container(raw_cfg, resolve=True)
            if not isinstance(as_container, dict):
                raise TypeError("Logging config must be a dict-like YAML.")
            cfg_dict = as_container
        else:
            cfg_dict = _default_logging_dict()
    else:
        cfg_dict = _default_logging_dict()

    _patch_logging_config(
        cfg_dict,
        debug_log_path=run_dir / "debug.log",
        console_level=str(console_level),
        file_level=str(file_level),
    )

    logging.config.dictConfig(cfg_dict)
    return logging.getLogger(_RSA_LOGGER_NAME)


def _default_logging_dict() -> Dict[str, Any]:
    """Return a minimal logging dictConfig that matches project expectations."""
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": "INFO",
                "formatter": "standard",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.FileHandler",
                "level": "DEBUG",
                "formatter": "standard",
                "filename": "debug.log",
                "mode": "w",
                "encoding": "utf-8",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
        "loggers": {
            "ortools": {"level": "WARNING"},
            "hydra": {"level": "WARNING"},
            "rsa": {"level": "DEBUG"},
            "rsa-test": {"level": "DEBUG"},
        },
    }


def _resolve_from_base(base_dir: Path, rel_or_abs: str) -> Path:
    """Resolve a path relative to base_dir if not absolute."""
    p = Path(rel_or_abs).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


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


def _read_optional_str(cfg: DictConfig, dotted: str) -> str:
    """Read an optional string dotted key from DictConfig."""
    cur: Any = cfg
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return ""
        cur = getattr(cur, part)
    return str(cur).strip() if cur is not None else ""
