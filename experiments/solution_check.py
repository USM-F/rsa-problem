import re
import numpy as np
from typing import Tuple


def info_from_file(file_name: str) -> Tuple[int, list]:
    with open(file_name, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    req_count = int(lines[0].split()[0])
    fs_num = int(lines[0].split()[1])
    requests = [tuple(map(int, line.split())) for line in lines[1 : 1 + req_count]]
    return fs_num, requests


def graph_from_file(file_name: str) -> Tuple[int, list]:
    with open(file_name, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    vertex_number, edge_number = map(int, lines[0].split())
    edges = []
    for line in lines[1 : 1 + edge_number]:
        v, u = map(int, line.split()[:2])
        edges.append((v, u))
        edges.append((u, v))  # undirected graph, add both directions

    return vertex_number, edges


def solution_from_file(file_name: str) -> dict:
    demand_pattern = re.compile(
        r"d(\d+)\s+width=(\d+)\s+left_slot=(\d+)\s+slots=\[([0-9 ]+)\]\s+"
        r"nodes=\[([0-9 ]+)\]\s+arcs=\[([^\]]+)\]"
    )

    solutions = {}

    with open(file_name, "r") as f:
        for line in f:
            line = line.strip()

            if line.startswith("spectrum_size:"):
                spectrum_size = int(line.split(":")[1])
                continue

            if not line.startswith("d"):
                continue

            m = demand_pattern.match(line)
            if not m:
                raise ValueError(f"Cannot parse line:\n{line}")

            d_id = int(m.group(1))
            width = int(m.group(2))
            slots = list(map(int, m.group(4).split()))
            nodes = list(map(int, m.group(5).split()))

            arcs_raw = m.group(6)
            arcs = []
            for a in arcs_raw.split():
                u, v = a.strip("()").split("->")
                arcs.append((int(u), int(v)))

            solutions[d_id] = {
                "width": width,
                "slots": slots,
                "nodes": nodes,
                "arcs": arcs,
            }

    return solutions, spectrum_size


def check_solution(
    edge_list_file: str, info_file: str, solution_file: str
) -> Tuple[list, int]:
    """
    Check if the solution is correct, generate a report on errors.
    """

    n, edge_list = graph_from_file(edge_list_file)
    fs_num, requests = info_from_file(info_file)
    solution, used_spectrum_size = solution_from_file(solution_file)

    errors = []

    if len(solution) != len(requests):
        errors.append(
            f"Number of requests in solution ({len(solution)}) != number of requests ({len(requests)})"
        )

    spectrum_usage = {}
    max_used_slot = -1

    for d_id, (src, dst, req_width) in enumerate(requests):
        if d_id not in solution:
            errors.append(f"Request d{d_id} is not served")
            continue

        sol = solution[d_id]

        # width check
        if sol["width"] != req_width:
            errors.append(
                f"d{d_id}: width mismatch (expected {req_width}, got {sol['width']})"
            )

        # slot contiguity
        if len(sol["slots"]) != req_width:
            errors.append(f"d{d_id}: incorrect number of slots")

        if sol["slots"] != list(range(sol["slots"][0], sol["slots"][-1] + 1)):
            errors.append(f"d{d_id}: slots are not contiguous")

        if sol["slots"][-1] >= fs_num:
            errors.append(f"d{d_id}: slots exceed spectrum size")

        if sol["slots"][-1] > max_used_slot:
            max_used_slot = sol["slots"][-1]

        # path endpoints
        nodes = sol["nodes"]
        if nodes[0] != src or nodes[-1] != dst:
            errors.append(
                f"d{d_id}: path endpoints incorrect (expected {src}->{dst}, got {nodes[0]}->{nodes[-1]})"
            )

        # arcs vs nodes consistency
        arcs = sol["arcs"]
        if len(arcs) != len(nodes) - 1:
            errors.append(f"d{d_id}: arcs/nodes length mismatch")

        for (u, v), nu, nv in zip(arcs, nodes[:-1], nodes[1:]):
            if u != nu or v != nv:
                errors.append(f"d{d_id}: nodes/arcs inconsistency")

            # graph connectivity
            if (u, v) not in edge_list:
                errors.append(f"d{d_id}: edge ({u}->{v}) not in graph")

            # spectrum conflict check
            for s in sol["slots"]:
                key = (u, v, s)
                if key in spectrum_usage:
                    errors.append(
                        f"Spectrum conflict on edge ({u}->{v}), slot {s} between d{d_id} and d{spectrum_usage[key]}"
                    )
                spectrum_usage[key] = d_id

    if max_used_slot != used_spectrum_size - 1:
        errors.append(
            f"Spectrum size mismatch (expected {used_spectrum_size}, but max used slot is {max_used_slot})"
        )

    return errors, used_spectrum_size
