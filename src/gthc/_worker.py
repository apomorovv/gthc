"""Run a single molecular construction with isolated CPU/GPU settings."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from pyscf import gto, lib
from threadpoolctl import threadpool_limits

from ._core import (
    atomic_model,
    atomic_quadrature,
    block_solve,
    charge_fit,
    linear,
    overlap_control,
    potentials,
    products,
    projection,
    runtime,
    sites,
    storage,
    windows,
)


def project(mol, case, tol, policy, gpu):
    """Couple the sampled AO pairs to selected Coulomb products on a separate grid."""
    x = storage.array(case / "x/X.npy")
    aux = charge_fit.basis_at(case)
    folder = case / "fit"
    raw_cache = case / "raw"
    quad = atomic_quadrature.adaptive(mol, tol, case / "quadrature")
    with np.load(quad, allow_pickle=False) as rule:
        key = storage.cache_key(str(rule["fingerprint"]), aux.key, storage.array_digest(x))
        stats = dict(quadrature_points=len(rule["weights"]), fine_points=int(rule["fine_count"]))

    potentials.choose_potential(mol, aux.pairs, aux.scale, case / "aux")
    raw = None
    # Shared windows reuse prepared potentials across all site rows. If memory
    # is limited, process bounded bands and whiten each band independently.
    if not (folder / "rhs_uncorrected.npy").exists() and windows.fits(x, len(aux.pairs), policy):
        details, raw = projection.projected_rhs(
            mol,
            x,
            aux,
            quad,
            runtime.cfg,
            policy,
            gpu,
            folder,
            key,
            raw_cache,
            band_label="all sites",
            all_sites=True,
        )
    else:
        details = projection.banded_projection(
            mol, x, aux, quad, policy, gpu, folder, key, raw_cache
        )
    stats.update(details)
    stats.update(overlap_control.corrected_rhs(mol, x, aux, quad, folder, policy, gpu, key, raw))
    return stats


def construct(mol, case, options, policy, gpu):
    """Build X and the product basis, assemble H, solve for Y, then constrain the response."""

    def stage(name, function, *args):
        marker = case / (name + ".json")
        if marker.is_file():
            runtime.say(f"Reusing completed {name} stage")
            return storage.read_json(marker)["values"]
        start = time.perf_counter()
        with runtime.live_stage(name):
            result = function(*args)
        storage.atomic_json(marker, dict(seconds=time.perf_counter() - start, values=result))
        return result

    def spatial():
        x = sites.spatial_x(mol, options["sites_per_ao"], case / "x")
        return dict(sites=x.shape[1])

    def select():
        aux = products.select_products(
            mol, options["products_per_ao"], case / "aux", runtime.cfg, policy
        )
        return dict(selected=len(aux.pairs), rank=aux.rank)

    def solve():
        probes = None
        if storage.read_json(lower / "factor.json")["mode"] == "out-of-core":
            probes = charge_fit.prepare_shared_solve(mol, case, policy)
        return block_solve.solve(
            x, case / "fit/rhs_corrected.npy", lower, case / "fit/Y.npy", policy, gpu, probes=probes
        )

    def response():
        y = storage.array(case / "fit/Y_corrected.npy")
        atomic_model.channels(mol, case, x, y, options["atomic_channels"], gpu)
        with np.load(case / "atomic_model/channels.npz", allow_pickle=False) as data:
            return dict(relative_residual=float(data["relative_residual"]))

    stage("spatial", spatial)
    x = storage.array(case / "x/X.npy")
    rank = stage("products", select)["rank"]
    stage("projection", project, mol, case, options["quad_tol"], policy, gpu)
    lower = case / "lower"
    plan = dict(mode="auto", block=0, target_k=rank)
    stage("metric", linear.factor_grid, x, lower, plan, policy, gpu)
    stage("solve", solve)
    stage("charge", charge_fit.fit, mol, case, policy, gpu)
    stage("atomic_model", response)
    storage.atomic_json(case / "complete.json", dict(sites=x.shape[1], rank=rank))


def main(case):
    for directory in ("x", "aux", "fit", "lower", "quadrature", "scratch"):
        (case / directory).mkdir(exist_ok=True)
    tempfile.tempdir = lib.param.TMPDIR = str(case / "scratch")
    options = storage.read_json(case / "settings.json")
    mol = gto.loads((case / "molecule.json").read_text())
    # PySCF JSON round trips can lose the second dimension of an empty ECP array.
    mol._ecpbas = np.ascontiguousarray(mol._ecpbas, dtype=np.int32).reshape(-1, gto.BAS_SLOTS)
    runtime.CPU_THREADS = options["threads"]
    lib.num_threads(runtime.CPU_THREADS)
    runtime.STOP_PATH = case / "STOP"
    runtime.JAX_CACHE_DIRECTORY = case / "jax_cache"
    runtime.cfg = runtime.FitSettings(
        cpu_memory_fraction=options["host_memory_fraction"],
        gpu_memory_fraction=options["gpu_memory_fraction"],
    )
    policy = runtime.RESOURCE_POLICY = runtime.ResourcePolicy(runtime.cfg)
    with threadpool_limits(limits=runtime.CPU_THREADS, user_api="blas"):
        gpu = runtime.open_gpu(options["execution"], policy)
        try:
            construct(mol, case, options, policy, gpu)
        except Exception as exc:
            if gpu is None or not (
                isinstance(exc, runtime.CPUFallbackRequired) or runtime.gpu_oom_error(exc)
            ):
                raise
            runtime.say(f"Retrying unfinished stages on CPU ({exc})")
            construct(mol, case, options, policy, None)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
