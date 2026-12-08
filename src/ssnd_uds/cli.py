"""Command-line interface for the two solution methods."""

import argparse
import json
from importlib.resources import files
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def main():
    parser = argparse.ArgumentParser(prog="ssnd-uds")
    commands = parser.add_subparsers(dest="method", required=True)
    direct = commands.add_parser("direct", help="Solve the extensive form")
    bounds = commands.add_parser("bounds", help="Compute PAM and inverse-partition bounds")
    for command in (direct, bounds):
        command.add_argument("instance", type=Path)
        command.add_argument("--config", type=Path, help="Override the packaged paper.toml")
    bounds.add_argument("--kappa", type=int, nargs="+", help="One or more cluster counts")
    bounds.add_argument("--cache", type=Path, help="Save or reuse a distance matrix")
    args = parser.parse_args()
    if not args.instance.is_file():
        parser.error(f"Instance file unavailable: {args.instance}")
    config = args.config or files("ssnd_uds").joinpath("configs", "paper.toml")
    with config.open("rb") as stream:
        settings = tomllib.load(stream)

    from .instance import load_instance
    data = load_instance(args.instance)
    if args.method == "direct":
        from .model import solve_direct
        result = solve_direct(data, **settings["direct"])
    else:
        from .bounds import ClusterBounds, Medoid_LB
        from .distances import distance_matrix
        from .partitions import CreateClusters, CreateInverseClusters

        parameters = settings["bounds"].copy()
        default_k = parameters.pop("kappa")
        counts = args.kappa or default_k
        if any(k < 1 or k > len(data.S) for k in counts):
            parser.error("Each cluster count must be between 1 and the scenario count")
        matrix = distance_matrix(data, args.instance, settings["distances"], args.cache)
        result = {}
        for k in counts:
            pam = CreateClusters(data, matrix, k)
            inverse, _ = CreateInverseClusters(data, pam, matrix, k)
            medoid = Medoid_LB(data, pam, threads=parameters["threads"])
            pam_lb, pam_ub = ClusterBounds(data, pam, **parameters)
            inverse_lb, inverse_ub = ClusterBounds(data, inverse, **parameters)
            result[k] = dict(medoid_lb=medoid, pam_lb=pam_lb, pam_ub=pam_ub,
                             inverse_lb=inverse_lb, inverse_ub=inverse_ub)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
