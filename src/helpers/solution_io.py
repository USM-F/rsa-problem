"""Solution serialization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List

from src.helpers.demand_sorting import sort_demands


def write_solution_txt(solution: Dict[str, Any], path: Path) -> None:
    """Write a deterministic TXT solution with arcs and spectrum slots."""
    lines: List[str] = [
        f"formulation: {solution.get('formulation')}",
        f"solver_type: {solution.get('solver_type')}",
        f"solution_method: {solution.get('solution_method')}",
        f"termination_reason: {solution.get('termination_reason')}",
        f"objective_value: {solution.get('objective_value')}",
        f"objective_raw_value: {solution.get('objective_raw_value')}",
        f"spectrum_size: {solution.get('spectrum_size')}",
        f"solve_wall_time_sec: {solution.get('solve_wall_time_sec')}",
        f"solver_time_sec: {solution.get('solver_time_sec')}",
        f"max_rss_mb: {solution.get('max_rss_mb')}",
        f"max_rss_delta_mb: {solution.get('max_rss_delta_mb')}",
        "",
    ]

    demands = sort_demands(solution.get("demands", []))
    for d in demands:
        demand_id = d.get("id")
        width = d.get("width")
        left = d.get("left_slot")
        slots = _fmt_int_list(d.get("slots", []))
        arcs = _fmt_arc_list(d.get("arcs", []))
        nodes = _fmt_int_list(_arcs_to_nodes(d.get("arcs", [])))

        lines.append(
            f"{demand_id} width={width} left_slot={left} slots=[{slots}] nodes=[{nodes}] arcs=[{arcs}]"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_int_list(values: Iterable[Any]) -> str:
    """Format iterable as space-separated ints."""
    out: List[str] = []
    for x in values:
        try:
            out.append(str(int(x)))
        except Exception:
            out.append(str(x))
    return " ".join(out)


def _fmt_arc_list(values: Iterable[Any]) -> str:
    """Format arcs as '(u->v)' tokens."""
    out: List[str] = []
    for a in values:
        if isinstance(a, (list, tuple)) and len(a) == 2:
            out.append(f"({a[0]}->{a[1]})")
        else:
            out.append(str(a))
    return " ".join(out)


def _arcs_to_nodes(arcs: Any) -> List[int]:
    """Convert contiguous arc list [(u,v),...] to node list [u,...,v]."""
    if not isinstance(arcs, list) or not arcs:
        return []
    first = arcs[0]
    if not (isinstance(first, (list, tuple)) and len(first) == 2):
        return []

    nodes: List[int] = []
    try:
        nodes.append(int(first[0]))
    except Exception:
        return []

    prev = nodes[0]
    for a in arcs:
        if not (isinstance(a, (list, tuple)) and len(a) == 2):
            return []
        u, v = a
        try:
            u_i = int(u)
            v_i = int(v)
        except Exception:
            return []
        if u_i != prev:
            return []
        nodes.append(v_i)
        prev = v_i

    return nodes
