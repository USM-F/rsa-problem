from __future__ import annotations

import logging
from typing import Dict, Tuple

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance

logger = logging.getLogger(__name__)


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
