"""Path-link constraints for the RSA MILP."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from ortools.math_opt.python import mathopt

from src.signal_routing.node_link.instance import RsaInstance
from src.signal_routing.path_link.paths import PathCandidate
from src.signal_routing.path_link.variables import PathLinkVariables

logger = logging.getLogger("rsa")


@dataclass(frozen=True)
class PathLinkIndex:
    """Precomputed indices for path-link constraints."""

    demand_paths: Tuple[Tuple[PathCandidate, ...], ...]
    arc_to_paths: Tuple[Dict[int, Tuple[int, ...]], ...]
    demands_by_arc: Dict[int, Tuple[int, ...]]
    conflict_pairs: Tuple[Tuple[int, int], ...]


def build_index(
    instance: RsaInstance, demand_paths: Tuple[Tuple[PathCandidate, ...], ...]
) -> PathLinkIndex:
    """Build constraint indices for arc usage and pair conflicts."""
    arc_to_paths: List[Dict[int, List[int]]] = []
    demands_by_arc: Dict[int, List[int]] = {}

    for d, paths in enumerate(demand_paths):
        a2p: Dict[int, List[int]] = {}
        for p_idx, p in enumerate(paths):
            for e in p.arc_idx:
                a2p.setdefault(int(e), []).append(int(p_idx))
        arc_to_paths.append({e: lst for e, lst in a2p.items()})
        for e in a2p:
            demands_by_arc.setdefault(int(e), []).append(int(d))

    demands_by_arc_t = {e: tuple(sorted(set(ds))) for e, ds in demands_by_arc.items()}
    conflict_pairs = _build_conflict_pairs(demands_by_arc_t)

    return PathLinkIndex(
        demand_paths=demand_paths,
        arc_to_paths=tuple(
            {e: tuple(ps) for e, ps in a2p.items()} for a2p in arc_to_paths
        ),
        demands_by_arc=demands_by_arc_t,
        conflict_pairs=conflict_pairs,
    )


def add_exactly_one_path(
    model: mathopt.Model,
    instance: RsaInstance,
    var: PathLinkVariables,
    idx: PathLinkIndex,
) -> None:
    """Add sum_p x[d,p] == 1 constraints."""
    count = 0
    for d, paths in enumerate(idx.demand_paths):
        expr = sum(var.x[(d, p)] for p in range(len(paths)))
        model.add_linear_constraint(expr=expr, lb=1.0, ub=1.0, name=f"one_path_d{d}")
        count += 1
    logger.debug("One-path constraints added: %d", count)


def add_makespan(
    model: mathopt.Model, instance: RsaInstance, var: PathLinkVariables
) -> None:
    """Add c >= l[d] + w[d] constraints."""
    for d, demand in enumerate(instance.demands):
        model.add_linear_constraint(
            var.l[d] + float(demand.width) <= var.c,
            name=f"makespan_d{d}",
        )
    logger.debug("Makespan constraints added: %d", len(instance.demands))


def add_share_activation_and_non_overlap(
    model: mathopt.Model,
    instance: RsaInstance,
    var: PathLinkVariables,
    idx: PathLinkIndex,
) -> None:
    """Add share-activation constraints and non-overlap for conflicting pairs."""
    if not idx.conflict_pairs:
        logger.debug("No conflicting pairs detected; skipping non-overlap.")
        return

    f = float(instance.spectrum_slots)
    widths = [float(d.width) for d in instance.demands]

    usage_cache: Dict[Tuple[int, int], mathopt.LinearExpression] = {}
    share_cnt = _add_share_activation(model, var, idx, usage_cache)
    noov_cnt = _add_pair_non_overlap(model, var, idx.conflict_pairs, widths, f)

    logger.debug("Share activation constraints added: %d", share_cnt)
    logger.debug("Non-overlap constraints added: %d", noov_cnt)


def _add_share_activation(
    model: mathopt.Model,
    var: PathLinkVariables,
    idx: PathLinkIndex,
    usage_cache: Dict[Tuple[int, int], mathopt.LinearExpression],
) -> int:
    """Add s[d1,d2] >= u[d1,e] + u[d2,e] - 1 constraints for each arc."""
    count = 0
    for e, demands in idx.demands_by_arc.items():
        if len(demands) <= 1:
            continue
        for d1, d2 in itertools.combinations(demands, 2):
            u1 = _usage_expr(var, idx.arc_to_paths[d1], d1, e, usage_cache)
            u2 = _usage_expr(var, idx.arc_to_paths[d2], d2, e, usage_cache)
            model.add_linear_constraint(
                var.s[(d1, d2)] >= u1 + u2 - 1.0,
                name=f"share_lb_d{d1}_d{d2}_e{e}",
            )
            count += 1
    for d1, d2 in idx.conflict_pairs:
        model.add_linear_constraint(
            var.o[(d1, d2)] <= var.s[(d1, d2)], name=f"order_le_share_d{d1}_d{d2}"
        )
        count += 1
    return count


def _add_pair_non_overlap(
    model: mathopt.Model,
    var: PathLinkVariables,
    pairs: Iterable[Tuple[int, int]],
    widths: List[float],
    f: float,
) -> int:
    """Add 2 non-overlap inequalities for each conflicting pair."""
    count = 0
    for d1, d2 in pairs:
        w1 = widths[d1]
        w2 = widths[d2]
        s = var.s[(d1, d2)]
        o = var.o[(d1, d2)]

        model.add_linear_constraint(
            var.l[d1] + w1 <= var.l[d2] + f * (1.0 - o) + f * (1.0 - s),
            name=f"noov_fwd_d{d1}_d{d2}",
        )
        model.add_linear_constraint(
            var.l[d2] + w2 <= var.l[d1] + f * o + f * (1.0 - s),
            name=f"noov_bwd_d{d1}_d{d2}",
        )
        count += 2
    return count


def _usage_expr(
    var: PathLinkVariables,
    arc_to_paths_d: Dict[int, Tuple[int, ...]],
    d: int,
    e: int,
    cache: Dict[Tuple[int, int], mathopt.LinearExpression],
) -> mathopt.LinearExpression:
    """Return u[d,e] = sum_{p uses e} x[d,p] with caching."""
    key = (int(d), int(e))
    if key in cache:
        return cache[key]
    ps = arc_to_paths_d.get(int(e), tuple())
    expr = 0.0 if not ps else sum(var.x[(d, p)] for p in ps)
    cache[key] = expr
    return expr


def _build_conflict_pairs(
    demands_by_arc: Dict[int, Tuple[int, ...]],
) -> Tuple[Tuple[int, int], ...]:
    """Compute all demand pairs that can share at least one arc."""
    pairs: set[Tuple[int, int]] = set()
    for demands in demands_by_arc.values():
        if len(demands) <= 1:
            continue
        for d1, d2 in itertools.combinations(demands, 2):
            pairs.add((int(d1), int(d2)))
    return tuple(sorted(pairs))
