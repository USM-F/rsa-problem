from typing import Optional, List, Tuple
from pathlib import Path
import random

DATA_PATH = Path(__file__).parent.joinpath("data")
REQUEST_DATA_PATH = DATA_PATH.joinpath("request_data")


def generate_distinct_pairs(d: int, n: int) -> List[Tuple[int, int]]:
    """
    Generate d distinct pairs from [1, ..., n] using uniform distribution.

    Args:
        d: Number of distinct pairs to generate
        n: Upper bound of the range [1, ..., n]

    Returns:
        A list of d distinct unordered pairs

    Raises:
        ValueError: If d > n*(n-1)/2 (maximum number of unordered pairs)
    """
    max_pairs = n * (n - 1) // 2
    if d > max_pairs:
        raise ValueError(
            f"Cannot generate {d} distinct pairs from range [1, {n}]. Maximum is {max_pairs}."
        )

    # Generate all possible pairs
    all_pairs = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)]

    # Sample d pairs uniformly without replacement
    return random.sample(all_pairs, d)


def generate_from_values_list(values_list: List[int]) -> int:
    return random.choice(values_list)


def generate_from_demands_and_FS(
    name: str,
    node_number: int,
    demand_number: int,
    fs_number: int,
    request_data_path: Path,
) -> None:
    distinct_pairs = generate_distinct_pairs(demand_number, node_number)
    with open(request_data_path / f"{name}_{demand_number}_{fs_number}.txt", "w") as f:
        f.write(f"{demand_number} {fs_number}\n")
        for pair in distinct_pairs:
            demand_width = generate_from_values_list([1, 2, 4])
            f.write(f"{pair[0]} {pair[1]} {demand_width}\n")


def generate_for_graph(
    graph_file: str,
    data_path: Path = DATA_PATH,
    request_data_path: Path = REQUEST_DATA_PATH,
    all: bool = True,
    demands: Optional[int] = None,
    fs: Optional[int] = None,
    params: Optional[dict] = None,
) -> None:
    if not all and (demands is None or fs is None):
        raise ValueError("If 'all' is False, both 'demands' and 'fs' must be provided.")

    with open(data_path / graph_file, "r") as f:
        first_line = f.readline().strip()
        node_number, _ = map(int, first_line.split())

    default_demands_number_list = [10, 20, 40]
    demands_number_list = (
        params.get("demands_number_list", default_demands_number_list)
        if params
        else default_demands_number_list
    )
    if params and "seed" in params:
        random.seed(params["seed"])

    if all:
        for demand_number in demands_number_list:
            for fs_number in [
                2 * demand_number,
                2 * demand_number + 10,
                2 * demand_number + 20,
                2 * demand_number + 30,
            ]:
                generate_from_demands_and_FS(
                    graph_file[:-10],
                    node_number,
                    demand_number,
                    fs_number,
                    request_data_path,
                )
    else:
        generate_from_demands_and_FS(
            graph_file.split(".")[0], node_number, demands, fs, request_data_path
        )
