"""Config loader for the node-link RSA pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig


def load_node_link_config(overrides: Optional[Iterable[str]] = None) -> DictConfig:
    """Load Hydra config for the node-link RSA pipeline."""
    config_dir = Path(__file__).resolve().parents[1] / "config" / "node_link"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="config", overrides=list(overrides or []))
