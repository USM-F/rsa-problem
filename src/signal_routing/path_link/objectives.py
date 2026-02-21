"""Path-link objectives for the RSA MILP."""

from __future__ import annotations

from ortools.math_opt.python import mathopt

from src.signal_routing.path_link.constraints import PathLinkIndex
from src.signal_routing.path_link.variables import PathLinkVariables


def spectrum_size_term(var: PathLinkVariables) -> mathopt.LinearExpression:
    """Return the primary objective term (minimize spectrum envelope c)."""
    return var.c


def path_length_term(
    var: PathLinkVariables, idx: PathLinkIndex
) -> mathopt.LinearExpression:
    """Return the secondary objective term (minimize total used arcs)."""
    return sum(
        float(len(p.arc_idx)) * var.x[(d, p_idx)]
        for d, paths in enumerate(idx.demand_paths)
        for p_idx, p in enumerate(paths)
    )
