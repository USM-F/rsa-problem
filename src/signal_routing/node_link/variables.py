"""Node-link variable definitions for the RSA MILP."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.instance import RsaInstance

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class NodeLinkVariables:
    """Container for node-link MILP variables."""

    y: Dict[Tuple[int, int], mathopt.Variable]
    l: Dict[int, mathopt.Variable]
    o: Dict[Tuple[int, int, int], mathopt.Variable]
    c: mathopt.Variable


def add_flow_variables(
    model: mathopt.Model, instance: RsaInstance
) -> Dict[Tuple[int, int], mathopt.Variable]:
    """Add y[d,e] binary arc usage variables."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    y = {
        (d, e): model.add_binary_variable(name=f"y_d{d}_e{e}")
        for d in range(num_d)
        for e in range(num_e)
    }
    logger.debug("Flow variables added: %d", len(y))
    return y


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


def add_ordering_variables(
    model: mathopt.Model, instance: RsaInstance
) -> Dict[Tuple[int, int, int], mathopt.Variable]:
    """Add o[d1,d2,e] ordering binaries for d1<d2 on each arc."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    o = {
        (d1, d2, e): model.add_binary_variable(name=f"o_d{d1}_d{d2}_e{e}")
        for d1 in range(num_d)
        for d2 in range(d1 + 1, num_d)
        for e in range(num_e)
    }
    logger.debug("Ordering variables added: %d", len(o))
    return o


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
