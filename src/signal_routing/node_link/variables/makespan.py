from __future__ import annotations

import logging

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance

logger = logging.getLogger(__name__)


def add_makespan_variable(
    model: mathopt.Model, instance: RsaInstance
) -> mathopt.Variable:
    """Add c integer spectrum envelope variable."""
    # Lower bound: at least the widest demand must fit.
    max_width = max(d.width for d in instance.demands)
    c = model.add_integer_variable(
        lb=float(max_width), ub=float(instance.spectrum_slots), name="c"
    )
    logger.debug(
        "Makespan variable added: lb=%d ub=%d", max_width, instance.spectrum_slots
    )
    return c
