from __future__ import annotations

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.data.instance import RsaInstance


def add_makespan_variable(
    model: mathopt.Model, instance: RsaInstance
) -> mathopt.Variable:
    """Add c integer spectrum envelope variable."""
    return model.add_integer_variable(
        lb=0.0, ub=float(instance.spectrum_slots), name="c"
    )
