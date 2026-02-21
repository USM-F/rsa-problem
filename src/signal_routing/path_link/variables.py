"""Path-link variable definitions for the RSA MILP."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.instance import RsaInstance

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class PathLinkVariables:
    """Container for path-link MILP variables."""

    x: Dict[Tuple[int, int], mathopt.Variable]
    l: Dict[int, mathopt.Variable]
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


def add_left_slot_variables(
    model: mathopt.Model, instance: RsaInstance
) -> Dict[int, mathopt.Variable]:
    """Add l[d] integer left-slot variables with tight bounds."""
    l: Dict[int, mathopt.Variable] = {}
    for d, demand in enumerate(instance.demands):
        ub = instance.spectrum_slots - demand.width
        if ub < 0:
            raise ValueError(f"Demand {demand.demand_id} width exceeds spectrum_slots.")
        l[d] = model.add_integer_variable(lb=0.0, ub=float(ub), name=f"l_d{d}")
    logger.debug("Left-slot variables added: %d", len(l))
    return l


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


def add_makespan_variable(
    model: mathopt.Model, instance: RsaInstance
) -> mathopt.Variable:
    """Add c integer spectrum envelope variable."""
    max_width = max(d.width for d in instance.demands)
    c = model.add_integer_variable(
        lb=float(max_width), ub=float(instance.spectrum_slots), name="c"
    )
    logger.debug(
        "Makespan variable added: lb=%d ub=%d", max_width, instance.spectrum_slots
    )
    return c
