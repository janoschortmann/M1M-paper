# Tactical Planning of an Integrated Multi-stakeholder Freight Transport System under Uncertainty in Demand and Supply

**Nadia Tahmasbi, Teodor Gabriel Crainic, Walter Rei, and Janosch Ortmann**

Companion code and benchmark instances for the paper, available as [Cahiers du GERAD G-2026-76](https://www.gerad.ca/en/papers/G-2026-76). The two-stage stochastic model selects freight services and shipment itineraries before demand and capacity are known, then evaluates how to serve shipments under each realized scenario.

## Benchmark instances

The benchmark comprises 54 base networks under three uncertainty regimes (low, medium, and high), giving 162 HDF5 instances. Each contains 100 equally probable scenarios with stored shipment volumes and service capacities. The networks span seven periods, with 10, 20, or 30 terminals, 50, 80, or 100 shipments, and two or four services per terminal pair.

The release manifest, `instances/manifest.csv`, indexes the files by network size, replication, and uncertainty regime. [Instance naming and HDF5 fields](instances/README.md)

## Requirements and installation

- **Python.** Use Python 3.12 for the setup below. The package declares Python 3.10 as its minimum.
- **Solver.** The paper uses Gurobi 12.0.0. Installation includes its Python interface, `gurobipy`. Configure a valid Gurobi license that supports the benchmark model size before running the solver.
- **Python dependencies.** pip installs NumPy, h5py, NetworkX, and pyclustering automatically. On Python 3.10 it also installs tomli. The package records the version constraints in [pyproject.toml](pyproject.toml).

From the directory containing `pyproject.toml`, create an environment and install the package. On macOS or Linux, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
ssnd-uds --help
```

## Running the methods

Place the selected benchmark HDF5 file in `instances/`. This checkout includes the checksum manifest for all 162 files. The original HDF5 files are pending transfer. You can run the tests below on their built-in example before obtaining the benchmark.

```bash
instance=instances/p7_t10_s1_k50_m2_0_us_low.h5
ssnd-uds direct "$instance"
ssnd-uds bounds "$instance" --kappa 10
```

The direct solve reports a feasible objective and the solver’s upper bound when available. The clustering method evaluates tactical plans using multidimensional knapsack recourse and computes bounds for PAM and inverse partitions. [Worked example and interpretation](examples/reference-run.md)

## Tests

Run these commands from the repository root.

```bash
python -m pip install '.[test]'
python -m pytest -q -rs
```

The solver tests use a four-scenario instance with a hand-calculated optimum. To run the data and partition checks without a Gurobi license, use `python -m pytest -q -rs -m "not solver"`. The archive check verifies every benchmark file against the manifest after the files are placed in `instances/`. An empty instance directory produces an explicit skip, and a partial transfer fails the check.

## Repository layout

```text
README.md
CITATION.cff
LICENSE
pyproject.toml
instances/
    README.md, manifest.csv, *.h5
src/ssnd_uds/
    instance.py       Load and validate benchmark data
    model.py          Build the extensive form and extract a tactical plan
    recourse.py       Evaluate a fixed plan under one scenario
    distances.py      Compute and store opportunity-cost distances
    partitions.py     Construct PAM and inverse partitions
    bounds.py         Compute medoid and cluster bounds
    cli.py            Run the direct and bounds commands
configs/paper.toml    Solver settings and cluster counts used in the paper
examples/reference-run.md
tests/
```

The implementation follows the research code. PAM uses a fixed seed of 0, and the reduced medoid model renormalizes the original probabilities of the selected medoids. The manuscript describes greedy initialization and cluster-mass weighting. The reference example records the historical outputs for comparison.

## Citation

Tahmasbi, N., Crainic, T. G., Rei, W., and Ortmann, J. (2026). *Tactical Planning of an Integrated Multi-stakeholder Freight Transport System under Uncertainty in Demand and Supply*. Les Cahiers du GERAD G-2026-76, GERAD, Montréal. [https://www.gerad.ca/en/papers/G-2026-76](https://www.gerad.ca/en/papers/G-2026-76)

```bibtex
@techreport{Tahmasbi2026Tactical,
  author      = {Tahmasbi, Nadia and Crainic, Teodor Gabriel and Rei, Walter and Ortmann, Janosch},
  title       = {Tactical Planning of an Integrated Multi-stakeholder Freight Transport System under Uncertainty in Demand and Supply},
  institution = {GERAD},
  address     = {Montr{\'e}al, QC, Canada},
  type        = {Les Cahiers du GERAD},
  number      = {G-2026-76},
  year        = {2026},
  month       = oct,
  url         = {https://www.gerad.ca/en/papers/G-2026-76}
}
```
