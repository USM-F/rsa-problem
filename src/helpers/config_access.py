"""Small strict config access helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

_MISSING = object()


def _get(cfg: Any, dotted: str, default: Any) -> Any:
    """Get dotted value from attribute/dict-like configs."""
    cur: Any = cfg
    for part in dotted.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return default
            cur = cur[part]
            continue
        try:
            cur = getattr(cur, part)
        except Exception:
            return default
    return cur


def required_str(cfg: Any, dotted: str) -> str:
    """Read required non-empty string."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING or not isinstance(v, str) or not v.strip():
        raise ValueError(f"Config key must be a non-empty string: {dotted}")
    return v.strip()


def required_bool(cfg: Any, dotted: str) -> bool:
    """Read required boolean."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING or not isinstance(v, bool):
        raise ValueError(f"Config key must be a bool: {dotted}")
    return bool(v)


def required_int(cfg: Any, dotted: str) -> int:
    """Read required int."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING or not isinstance(v, int):
        raise ValueError(f"Config key must be an int: {dotted}")
    return int(v)


def required_float(cfg: Any, dotted: str) -> float:
    """Read required float."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING or not isinstance(v, (int, float)):
        raise ValueError(f"Config key must be a float: {dotted}")
    return float(v)


def optional_str(cfg: Any, dotted: str, *, default: str) -> str:
    """Read optional non-empty string."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING:
        return str(default)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"Config key must be a non-empty string: {dotted}")
    return v.strip()


def optional_bool(cfg: Any, dotted: str, *, default: bool) -> bool:
    """Read optional boolean."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING:
        return bool(default)
    if not isinstance(v, bool):
        raise ValueError(f"Config key must be a bool: {dotted}")
    return bool(v)


def optional_int(cfg: Any, dotted: str, *, default: int) -> int:
    """Read optional int."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING:
        return int(default)
    if not isinstance(v, int):
        raise ValueError(f"Config key must be an int: {dotted}")
    return int(v)


def optional_int_or_none(
    cfg: Any, dotted: str, *, default: Optional[int]
) -> Optional[int]:
    """Read optional int-or-None."""
    v = _get(cfg, dotted, _MISSING)
    if v is _MISSING:
        return default
    if v is None:
        return None
    if not isinstance(v, int):
        raise ValueError(f"Config key must be an int or None: {dotted}")
    return int(v)


def resolve_from_base(base_dir: Path, rel_or_abs: str) -> Path:
    """Resolve a path relative to base_dir if not absolute."""
    p = Path(rel_or_abs).expanduser()
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()
