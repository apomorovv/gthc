"""Generate scaling and energy figures from CSV files without rerunning any calculation."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def records(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def scaling(path):
    rows = sorted(records(path), key=lambda r: int(r["nao"]))

    def column(key):
        return np.array([float(r[key]) for r in rows])

    n = column("nao")
    seconds = column("stage_sum_s")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    left.loglog(n, seconds, "o-", label="All stages", color="#153555")
    left.loglog(n, column("projection_s"), "s-", label="Projection", color="#dc7728")
    if len(np.unique(n)) >= 3:
        exponent, intercept = np.polyfit(np.log(n), np.log(seconds), 1)
        left.loglog(
            n,
            np.exp(intercept) * n**exponent,
            "--",
            color="#777777",
            label=f"Fit exponent {exponent:.2f}",
        )
    left.set(xlabel="Atomic orbitals", ylabel="Construction time (s)")
    retained = column("XY_bytes") + column("response_bytes")
    right.loglog(n, retained / 2**20, "o-", color="#147b76", label="X, Y, A, B")
    explicit = retained - column("XY_bytes") + column("Z_bytes") + 8 * n * column("R")
    right.loglog(n, explicit / 2**20, "s-", color="#934961", label="X, dense Z, A, B")
    right.set(xlabel="Atomic orbitals", ylabel="Final storage (MiB)")
    for ax in (left, right):
        ax.grid(True, alpha=0.2)
        ax.legend(frameon=False)
        if len(rows) <= 5:
            ax.set_xticks(n, labels=[str(int(v)) for v in n])
            ax.minorticks_off()
    return fig


def accuracy(path):
    rows = records(path)
    methods = [key for key in rows[0] if key.endswith("_mHa")]
    if not methods:
        return None
    fig, ax = plt.subplots(figsize=(max(7, len(rows) * 0.8), 4.5), layout="constrained")
    x = np.arange(len(rows))
    width = 0.8 / len(methods)
    for i, key in enumerate(methods):
        values = [float(row.get(key) or "nan") for row in rows]
        ax.bar(
            x + (i - (len(methods) - 1) / 2) * width, values, width, label=key.removesuffix("_mHa")
        )
    ax.set_xticks(x, [r["system"] for r in rows], rotation=35, ha="right")
    ax.axhline(0, color="#1a303f", lw=0.8)
    ax.set_ylabel("Signed energy error (mHa)")
    ax.legend(frameon=False, ncol=len(methods))
    return fig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("results"))
    args = cli.parse_args()
    for name, render in [("water_scaling", scaling), ("molecular_accuracy", accuracy)]:
        path = args.output / f"{name}.csv"
        if not path.is_file():
            continue
        fig = render(path)
        if fig is not None:
            fig.savefig(path.with_suffix(".png"), dpi=180)
            plt.close(fig)
            print(f"Wrote {path.with_suffix('.png')}")


if __name__ == "__main__":
    main()
