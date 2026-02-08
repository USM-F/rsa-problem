# RSA Problem Solver

Routing and Spectrum Allocation (RSA) solver.

This repository contains a **node-link** MILP model implemented with **Google OR-Tools MathOpt**


## CLI

### Solve (node-link)

The CLI requires a Hydra config directory and uses **TXT** inputs.

#### Pass input as (directory + file name)

```bash
python3 rsa.py --config-dir src/config/node_link solve-node-link \
  --requests-dir test/data/request_data --request-name UKNet_40_110.txt \
  --graphs-dir test/data --graph-name UKNet_graph.txt
```

Artifacts for every run are stored in `runs/`:
- resolved config (`config.yaml`)
- copied inputs (`<request>.txt`, `<graph>.txt`) if enabled in config
- solution (`solution.txt`)
- debug log (`debug.log`)
- visualizations (`graph.png`, `spectrum.png`) if enabled

## Input format (TXT)

### Request file (TXT)

- first line: `<num_demands> <spectrum_slots>`
- then `<num_demands>` lines: `source target width`

**Node IDs are 1-based everywhere** (both in input files and internal model).

Example `UKNet_2_10.txt`:

```text
2 10
1 5 2
3 7 4
```

### Graph file (TXT)

- first line: `<num_nodes> <num_links>`
- then `<num_links>` lines: `u v` (undirected links)
- the loader automatically adds both arcs `u->v` and `v->u`

Example `UKNet_graph.txt`:

```text
7 6
1 2
2 3
3 4
4 5
5 6
6 7
```

## Solver logs

Solver/native stdout+stderr are always captured into `debug.log`.
If `solver.enable_output=true`, they are also shown on the console.

## Testing

```bash
python3 -m unittest discover
```

## Code formatting (Black)

1) Install dev dependencies:

```bash
pip install -r requirements-dev.txt
```

2) Format:

```bash
python3 -m black .
```

Black is configured in `pyproject.toml`.

## Run example via config
```bash
python3 rsa.py --config-dir src/config/node_link solve-node-link
```

# or with additional overrides
```bash
python3 rsa.py --config-dir src/config/node_link solve-node-link \
  --requests-dir test/data/request_data --request-name UKNet_40_110.txt \
  --graphs-dir test/data --graph-name UKNet_graph.txt \
  --run-mode overwrite --solver-type CP_SAT
```