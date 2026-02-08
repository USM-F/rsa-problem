from __future__ import annotations

import logging
from typing import Dict

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance

logger = logging.getLogger(__name__)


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
