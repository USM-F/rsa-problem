"""Path-link variable definitions for the RSA MILP."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

from ortools.math_opt.python import mathopt

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class PathLinkVariables:
    """Container for path-link MILP variables."""

    x: Dict[Tuple[int, int], mathopt.Variable]
    left_slot: Dict[int, mathopt.Variable]
    s: Dict[Tuple[int, int], mathopt.Variable]
    o: Dict[Tuple[int, int], mathopt.Variable]
    c: mathopt.Variable


def add_path_choice_variables(
    model: mathopt.Model, num_demands: int, num_paths: Dict[int, int]
) -> Dict[Tuple[int, int], mathopt.Variable]:
    """Add x[d,p] binary path-selection variables."""
    x = {
        (d, p): model.add_binary_variable(name=f"x_d{d}_p{p}")
        for d in range(num_demands)
        for p in range(num_paths[d])
    }
    logger.debug("Path choice variables added: %d", len(x))
    return x


def add_pair_variables(
    model: mathopt.Model, pairs: Tuple[Tuple[int, int], ...]
) -> Tuple[
    Dict[Tuple[int, int], mathopt.Variable], Dict[Tuple[int, int], mathopt.Variable]
]:
    """Add s[d1,d2] and o[d1,d2] binaries for conflicting demand pairs."""
    s = {k: model.add_binary_variable(name=f"s_d{k[0]}_d{k[1]}") for k in pairs}
    o = {k: model.add_binary_variable(name=f"o_d{k[0]}_d{k[1]}") for k in pairs}
    logger.debug("Pair variables added: s=%d o=%d", len(s), len(o))
    return s, o
