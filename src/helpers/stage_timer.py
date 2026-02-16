"""Stage timer context manager for logging elapsed time of stages."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

import logging


@contextmanager
def stage(logger: logging.Logger, name: str) -> Iterator[None]:
    """Log stage start/end with elapsed time."""
    start = time.perf_counter()
    logger.info("==> [START] %s", name)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("<== [END] %s (elapsed time: %.2fs)", name, elapsed)
