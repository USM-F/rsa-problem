from __future__ import annotations

from typing import Dict, Tuple

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance


def add_flow_variables(
    model: mathopt.Model, instance: RsaInstance
) -> Dict[Tuple[int, int], mathopt.Variable]:
    """Add y[d,e] binary arc usage variables."""
    num_d = len(instance.demands)
    num_e = len(instance.graph.arcs)
    return {
        (d, e): model.add_binary_variable(name=f"y_d{d}_e{e}")
        for d in range(num_d)
        for e in range(num_e)
    }
