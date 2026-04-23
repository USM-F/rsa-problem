"""Node-link variable definitions for the RSA MILP."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Tuple

from ortools.math_opt.python import mathopt

from src.signal_routing.instance import RsaInstance

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class NodeLinkVariables:
    """Container for node-link MILP variables."""

    y: Dict[Tuple[int, int], mathopt.Variable]
    left_slot: Dict[int, mathopt.Variable]
    o: Dict[Tuple[int, int], mathopt.Variable]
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


def add_ordering_variables(
    model: mathopt.Model, instance: RsaInstance
) -> Dict[Tuple[int, int], mathopt.Variable]:
    """Add o[d1,d2] ordering binaries for d1<d2 (shared across all arcs)."""
    num_d = len(instance.demands)
    o = {
        (d1, d2): model.add_binary_variable(name=f"o_d{d1}_d{d2}")
        for d1 in range(num_d)
        for d2 in range(d1 + 1, num_d)
    }
    logger.debug("Ordering variables added: %d", len(o))
    return o
