"""Small deterministic parsing helpers for TXT inputs."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple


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
