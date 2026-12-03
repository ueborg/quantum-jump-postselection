"""Simulate one independent clone population and record its CMI in bits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .population import checkpoints, observation_schedule


def simulate(L, lam, zeta, N_c, T, seed, output, observation_interval=8.0):
    """Write one population's inputs, checkpoint measurements and time averages."""
    if L < 4 or L % 4 or N_c < 1 or seed < 0:
        raise ValueError(
            "Use a positive multiple of four sites, at least one clone and a nonnegative seed."
        )
    if not (0 <= lam <= 1 and 0 < zeta <= 1):
        raise ValueError("Expected 0 ≤ coupling ≤ 1 and 0 < zeta ≤ 1.")
    if not all(np.isfinite(t) and t > 0 for t in (T, observation_interval)):
        raise ValueError("Duration and observation interval must be finite and positive.")
    schedule = observation_schedule(L, lam, T, observation_interval)
    parameters = dict(
        L=L, lam=lam, zeta=zeta, N_c=N_c, T=T, seed=seed, observation_interval=observation_interval
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")

    rows = []
    with (output / "checkpoints.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["window", "target_time", "time", "pre_CMI", "post_CMI", "log_normalizer"],
        )
        writer.writeheader()
        for row in checkpoints(L, lam, zeta, N_c, seed, schedule):
            writer.writerow(row)
            stream.flush()
            rows.append(row)

    # Assign checkpoints by their requested time. The measured state is at
    # the end of the corresponding cloning window.
    means = {}
    for name, lo, hi in [("full", T / 2, T), ("early", T / 2, 3 * T / 4), ("late", 3 * T / 4, T)]:
        values = [row["pre_CMI"] for row in rows if lo < row["target_time"] <= hi]
        means["CMI_" + name] = float(np.mean(values)) if values else None
    (output / "summary.json").write_text(
        json.dumps({**parameters, **means}, indent=2, allow_nan=False) + "\n"
    )
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--size", type=int, required=True, help="Number of sites (multiple of four)"
    )
    parser.add_argument(
        "--coupling", type=float, required=True, help="Bond-monitoring fraction λ in [0,1]"
    )
    parser.add_argument(
        "--zeta", type=float, required=True, help="Per-click acceptance weight in (0,1]"
    )
    parser.add_argument(
        "--clones", type=int, required=True, help="Number of trajectories in the population"
    )
    parser.add_argument("--time", type=float, required=True, help="Final simulation time")
    parser.add_argument("--seed", type=int, required=True, help="Independent population seed")
    parser.add_argument(
        "--observation-interval",
        type=float,
        default=8.0,
        help="Spacing between requested observations (default 8)",
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    args = parser.parse_args()
    simulate(
        args.size,
        args.coupling,
        args.zeta,
        args.clones,
        args.time,
        args.seed,
        args.output,
        args.observation_interval,
    )


if __name__ == "__main__":
    main()
