from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from ortools.math_opt.python import mathopt


@dataclass(frozen=True)
class NodeLinkVariables:
    """Container for node-link variables."""

    y: Dict[Tuple[int, int], mathopt.Variable]
    l: Dict[int, mathopt.Variable]
    o: Dict[Tuple[int, int, int], mathopt.Variable]
    c: mathopt.Variable
