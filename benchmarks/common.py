"""Shared command-line options, construction and diagnostics for both studies."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from pyscf import lib

from gthc import build_thc
from gthc._core import runtime, storage

from .monitor import Sampler
from .probes import integral_probe

STAGES = ("spatial", "products", "projection", "metric", "solve", "charge", "atomic_model")


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--output", type=Path, default=Path("results"))
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--execution", choices=["cpu", "auto"], default="cpu")
    cli.add_argument("--sites-per-ao", type=float, default=25)
    cli.add_argument("--products-per-ao", type=float, default=5.0)
    cli.add_argument("--quad-tol", type=float, default=1e-5)
    cli.add_argument("--atomic-channels", type=int, choices=(0, 1, 2), default=1)
    cli.add_argument("--samples", type=int, default=16, help="ERI samples per stratum, 0 disables")
    cli.add_argument("--benchmark-jk", action="store_true", help="Time Y and packed Z applications")
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--keep-z", action="store_true", help="Keep a complete packed Z on disk")
    cli.add_argument("--verbose", action="store_true", help="Stream construction progress")
    return cli


def configure(cli):
    args = cli.parse_args()
    if args.samples < 0 or args.repeats < 1 or args.threads < 1:
        cli.error("Use nonnegative samples and positive repeats and threads.")
    if args.keep_z and not args.benchmark_jk:
        cli.error("--keep-z requires --benchmark-jk")
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    args.threads = runtime.available_cpu_threads(args.threads)
    lib.num_threads(args.threads)
    runtime.CPU_THREADS = args.threads
    runtime.JAX_CACHE_DIRECTORY = args.output / "jax_cache"
    runtime.RESOURCE_POLICY = runtime.ResourcePolicy(runtime.FitSettings())
    return args


def construct(name, mol, args, study):
    with Sampler(disk_root=args.output / "factors", include_children=True) as sample:
        start = time.perf_counter()
        fit = build_thc(
            mol,
            workdir=args.output / "factors",
            threads=args.threads,
            execution=args.execution,
            sites_per_ao=args.sites_per_ao,
            products_per_ao=args.products_per_ao,
            quad_tol=args.quad_tol,
            atomic_channels=args.atomic_channels,
            verbose=args.verbose,
        )
        elapsed = time.perf_counter() - start
    case = fit.workdir
    out = args.output / study / name / case.name
    out.mkdir(parents=True, exist_ok=True)
    records = {key: storage.read_json(case / f"{key}.json") for key in STAGES}
    timings = {key + "_s": rec["seconds"] for key, rec in records.items()}
    row = dict(
        system=name,
        basis=str(mol.basis),
        nao=mol.nao,
        R=fit.X.shape[1],
        k=fit.Y.shape[1],
        channels=len(fit.A),
        XY_bytes=fit.X.nbytes + fit.Y.nbytes,
        response_bytes=fit.A.nbytes + fit.B.nbytes,
        Z_bytes=8 * fit.Y.shape[0] ** 2,
        stage_sum_s=sum(timings.values()),
        call_s=elapsed,
        call_rss_bytes=sample.rss,
        call_vram_bytes=sample.vram,
        call_disk_growth_bytes=sample.fields()["case_disk_sample_growth_bytes"],
        **timings,
        quadrature_points=records["projection"]["values"]["quadrature_points"],
        grid_residual=records["solve"]["values"]["grid_residual"],
        fragment_residual=records["charge"]["values"]["relative_after"],
        molecular_residual=records["atomic_model"]["values"]["relative_residual"],
        directory=str(out),
    )
    print(f"{name}: {fit} | build call {elapsed:.2f} s", flush=True)
    storage.atomic_json(out / "construction.json", row)
    storage.atomic_json(out / "options.json", vars(args))
    if args.samples:
        probe = integral_probe(mol, case, args.samples, 749)
        storage.atomic_json(out / "quartets.json", probe)
        for stat in probe["summary"]:
            print(f"  {stat['stratum']}: {stat['n']} quartets, RMS {stat['rms_Ha']:.3e} Ha")
    return fit, out, row


def summary(output, name, rows):
    path = output / (name + ".csv")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def benchmark_jk(fit, occupied, out, args, gpu):
    """Use identical occupied orbitals for the notebook's two timed representations."""
    from .timing import apply_arm

    folder = out / "timings"
    folder.mkdir(exist_ok=True)
    storage.atomic_npy(folder / "occ.npy", occupied)
    config = dict(
        atomic_channels=len(fit.A), repeats=args.repeats, keep_z=args.keep_z, threads=args.threads
    )
    results = {}
    for kind in ("y", "z"):
        results[kind] = apply_arm(fit.workdir, config, runtime.RESOURCE_POLICY, gpu, kind, folder)
    results["formation"] = storage.read_json(folder / "form_z.json")
    for key in ("J", "K"):
        y, z = [storage.array(folder / f"{key}_{kind}.npy") for kind in ("y", "z")]
        error = np.linalg.norm(y - z) / max(np.linalg.norm(y), 1e-300)
        results["relative_" + key] = error
        if not np.isfinite(error) or error > 1e-8:
            raise ArithmeticError(f"Y/Z {key} discrepancy {error:.3e}")
    storage.atomic_json(folder / "summary.json", results)
    return dict(
        jk_Y_s=results["y"]["median_s"],
        jk_Z_s=results["z"]["median_s"],
        form_Z_s=results["formation"]["seconds"],
    )
