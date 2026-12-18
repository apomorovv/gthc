"""Remove the atom-centred, constant-potential part of the dual-grid integration error."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyscf import dft, lib
from threadpoolctl import threadpool_limits

from . import integrals, potentials, runtime, storage
from .tiles import balanced_strips
from .worksets import slices


def gram_threads(a, w, maximum):
    """Select the BLAS team on the observed weighted AO block."""
    if maximum <= 1 or a.shape[1] <= 16:
        return 1
    weighted = np.ascontiguousarray((w[:, None] * a).T)
    widths = sorted({1, min(4, maximum), maximum})
    times = {}
    for width in widths:
        with threadpool_limits(limits=width, user_api="blas"):
            _ = weighted @ a
            samples = []
            for _ in range(3):
                start = time.perf_counter()
                _ = weighted @ a
                samples.append(time.perf_counter() - start)
            times[width] = np.median(samples)
    return min(widths, key=times.get)


def overlap_defect(mol, quadrature, folder, policy):
    """S_exact - sum_q w_q phi(q) phi(q).T, in the original AO basis."""
    final = folder / "overlap_defect.npy"
    if final.exists():
        return storage.array(final)
    partial = folder / "overlap_partial.npz"
    if partial.exists():
        with np.load(partial) as record:
            defect, start = record["defect"], int(record["points"])
    else:
        defect, start = mol.intor_symmetric("int1e_ovlp"), 0
    with np.load(quadrature) as rule:
        coords, weights = rule["coords"], rule["weights"]
    width = max(1, min(1536, policy.host_budget() // (64 * mol.nao)))
    last = time.monotonic()
    from contextlib import ExitStack

    tuned = False
    with ExitStack() as pools:
        for first in range(start, len(weights), width):
            runtime.check_cancel()
            stop = min(first + width, len(weights))
            phi = dft.numint.eval_ao(mol, coords[first:stop])
            ids = np.flatnonzero(np.max(np.abs(phi), axis=0) > 1e-16)
            a = np.ascontiguousarray(phi[:, ids])
            if not tuned and len(ids):
                threads = gram_threads(a, weights[first:stop], runtime.CPU_THREADS)
                pools.enter_context(threadpool_limits(limits=threads, user_api="blas"))
                runtime.say(f"Overlap tiles: PySCF OpenMP={runtime.CPU_THREADS}, BLAS={threads}")
                tuned = True
            defect[np.ix_(ids, ids)] -= (weights[first:stop, None] * a).T @ a
            if time.monotonic() - last >= 30:
                storage.atomic_npz(partial, defect=defect, points=stop)
                last = time.monotonic()
            runtime.progress_update(
                "overlap_defect",
                f"AO overlap quadrature {stop:,}/{len(weights):,}",
                force=stop == len(weights),
            )
    storage.atomic_npy(final, defect)
    partial.unlink(missing_ok=True)
    return storage.array(final)


def nuclear_potentials(mol, basis, path, policy):
    """Whiten the selected-product Coulomb potentials at every nuclear position."""
    source = integrals.ProductIntegrals(mol, basis.pairs)
    count = max(1, min(runtime.CPU_THREADS, len(source.strips)))
    groups = balanced_strips(source, count)
    matrix, done = storage.resumable_matrix(
        path, (mol.natm, basis.rank), "centre-potentials-v1", axis=0, order="C"
    )
    centres = mol.atom_coords()
    width = max(1, min(mol.natm, policy.host_budget() // (64 * len(basis.pairs))))
    with ThreadPoolExecutor(count, initializer=lambda: lib.num_threads(1)) as pool:
        for i in range(done, len(centres), width):
            runtime.check_cancel()
            sl = slice(i, min(i + width, len(centres)))
            v = np.empty((sl.stop - i, len(basis.pairs)), order="F")
            potentials.tabulate_product_potentials(source, centres[sl], v, pool, groups)
            matrix[sl] = basis.whiten(v)
            storage.commit_matrix(path, matrix, "centre-potentials-v1", sl.stop)
    return matrix


def multiply(a, b):
    return a @ b


def corrected_rhs(mol, x, basis, rule, folder, policy, gpu, fit_key, raw_view=None):
    """H[g,a] = H_quadrature[g,a] + sum_A M[g,A] v_whitened[A,a]."""
    with runtime.live_stage("Integrate AO overlap on the projection rule"):
        ds = overlap_defect(mol, rule, folder, policy)
    with runtime.live_stage("Integrate selected potentials at atomic centres"):
        v = nuclear_potentials(mol, basis, folder / "centre_potentials.npy", policy)
    raw = storage.array(folder / "rhs_uncorrected.npy") if raw_view is None else raw_view
    path = folder / "rhs_corrected.npy"
    h, done = storage.resumable_matrix(path, (raw.shape[0], basis.rank), fit_key, axis=0, order="F")
    host, device = runtime.resource_limits(policy, gpu)
    # The CPU can stream the AO defect even when a single device cannot hold it.
    tiles = runtime.TileDevice(gpu, "auto")
    keep = {}
    free = device
    allowed = {}
    for name, a in (("overlap_times_x", ds), ("centre_control", v)):
        allowed[name] = gpu is not None and a.nbytes + 8 * (mol.nao + basis.rank + mol.natm) < free
        if allowed[name]:
            free -= a.nbytes
    budget = min(host, free) if gpu and any(allowed.values()) else host
    p = len(basis.pairs)
    r = raw.shape[0]
    row_words = 4 * mol.nao + 6 * basis.rank + 3 * p + 3 * mol.natm
    width = max(1, min(r, 8192, host // (8 * row_words), budget // (8 * row_words)))
    # Cache the eigenbasis in separate column blocks. This avoids an oversized
    # device allocation and repeats only the smaller panel upload.
    transform = []
    can_cache = (
        raw_view is not None
        and gpu
        and not basis.cholesky
        and basis.factor.nbytes + 8 * min(1024, width) * row_words < free
    )
    if can_cache:
        width = min(width, (free - basis.factor.nbytes) // (8 * row_words))
    width = max(1, width)
    if 512 <= width < r:
        width = 512 * (width // 512)

    def mult(name, fixed, panel, on_left):
        def cpu():
            return fixed @ panel if on_left else panel @ fixed

        def accelerate():
            if name not in keep:
                keep[name] = gpu.array(fixed)
            dp = gpu.array(panel)
            args = (keep[name], dp) if on_left else (dp, keep[name])
            return gpu.host(gpu.call(name, multiply, *args))

        result = tiles.run(name, cpu, accelerate if allowed[name] else None)
        if tiles.choices.get(name) == "cpu":
            keep.pop(name, None)
        return result

    def whiten(panel):
        if raw_view is None:
            return panel
        if not can_cache or not tiles.can_use("selected_whitening"):
            return basis.whiten(panel)

        def accelerated():
            dp = gpu.array(panel)
            result = np.empty((len(panel), basis.rank))
            block = max(1, min(8192, (2**30) // p))
            for j, c in enumerate(slices(basis.rank, block)):
                if j == len(transform):
                    transform.append(gpu.array(np.ascontiguousarray(basis.factor[:, c])))
                result[:, c] = gpu.host(gpu.call("whiten_selected", multiply, dp, transform[j]))
            return result

        result = tiles.run("selected_whitening", lambda: basis.whiten(panel), accelerated)
        if tiles.choices.get("selected_whitening") == "cpu":
            transform.clear()
        return result

    bounds = mol.aoslice_by_atom()[:, 2:]
    last_flush = time.monotonic()
    with runtime.live_stage("Add the exact-overlap correction to the dual-grid RHS"):
        for first in range(done, raw.shape[0], width):
            runtime.check_cancel()
            s = slice(first, min(raw.shape[0], first + width))
            xx = x[:, s]
            dx = mult("overlap_times_x", ds, xx, True)
            m = np.column_stack([np.einsum("ig,ig->g", xx[a:b], dx[a:b]) for a, b in bounds])
            del dx
            values = whiten(raw[s])
            correction = mult("centre_control", v, m, False)
            np.add(values, correction, out=h[s])
            del values, correction
            if s.stop == r or time.monotonic() - last_flush >= runtime.cfg.checkpoint_seconds:
                storage.commit_matrix(path, h, fit_key, s.stop)
                last_flush = time.monotonic()
            runtime.progress_update(
                "correct_rhs",
                f"Overlap-corrected RHS rows {s.stop:,}/{r:,}",
                force=s.stop == r,
            )
    return dict(
        overlap_defect_frobenius=float(np.linalg.norm(ds)),
        correction_centres=mol.natm,
        correction_backends=tiles.choices,
    )
