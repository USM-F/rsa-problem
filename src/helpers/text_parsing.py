"""Small deterministic parsing helpers for TXT inputs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Tuple


def read_data_lines(path: Path) -> List[str]:
    """Read non-empty non-comment lines."""
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"Empty input file: {path}")
    return lines


def parse_two_ints(text: str, path: Path, *, ctx: str) -> Tuple[int, int]:
    """Parse two ints with context."""
    parts = text.split()
    if len(parts) != 2:
        raise ValueError(f"Invalid {ctx} in {path} (expected 2 ints): {text!r}")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid {ctx} in {path} (expected ints): {text!r}") from exc


def parse_three_ints(text: str, path: Path, *, ctx: str) -> Tuple[int, int, int]:
    """Parse three ints with context."""
    parts = text.split()
    if len(parts) != 3:
        raise ValueError(f"Invalid {ctx} in {path} (expected 3 ints): {text!r}")
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError as exc:
        raise ValueError(f"Invalid {ctx} in {path} (expected ints): {text!r}") from exc


def infer_index_offset(
    node_ids: Iterable[int],
    num_nodes: int,
    path: Path,
    *,
    ctx: str,
    logger: logging.Logger,
) -> int:
    """Infer 0/1-based indexing offset from observed node ids."""
    ids = list(node_ids)
    is_zero_based = all(0 <= x < num_nodes for x in ids)
    is_one_based = all(1 <= x <= num_nodes for x in ids)

    if is_zero_based and not is_one_based:
        return 0
    if is_one_based and not is_zero_based:
        return 1
    if not is_zero_based and not is_one_based:
        raise ValueError(
            f"Node ids out of range for {ctx} in {path}: min={min(ids)} max={max(ids)} num_nodes={num_nodes}"
        )

    logger.warning(
        "Ambiguous node indexing for %s in %s (ids in [1, n-1]); assuming 1-based.",
        ctx,
        path,
    )
    return 1
