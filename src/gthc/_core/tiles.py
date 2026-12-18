"""Plan and contract bounded tiles of squared AO overlaps and selected potentials."""

import gc
import math
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace

import numpy as np
from pyscf import __version__ as pyscf_version
from pyscf import dft, lib
from threadpoolctl import threadpool_limits

from . import potentials, runtime
from .integrals import ProductIntegrals
from .potentials import tabulate_product_potentials
from .runtime import (
    GIB,
    SEED,
    CPUFallbackRequired,
    check_cancel,
    gpu_oom_error,
    resource_limits,
    say,
)
from .storage import atomic_json, cache_key, read_json


def screened_quadrature_aos(phi, x_max, rtol):
    # Remove the same AO rows for every sparse point. The omitted contribution
    # to |sum_mu phi_mu X_mu| is at most rtol * sum_mu max|phi_mu| max|X_mu|.
    bound = np.max(np.abs(phi), axis=0) * x_max
    return np.flatnonzero(bound > (rtol / len(bound)) * bound.sum()).astype(np.int32)


def product_centers(mol, pairs):
    shells = np.searchsorted(mol.ao_loc_nr()[1:], pairs, side="right")
    positions = mol.atom_coords()[np.array([mol.bas_atom(i) for i in range(mol.nbas)])[shells]]
    exponents = np.array([mol.bas_exp(i).min() for i in range(mol.nbas)])[shells]
    return np.einsum("ij,ijk->ik", exponents, positions) / exponents.sum(axis=1)[:, None]


def compress_far_potentials(raw, scale, centers, q, sketch, rtol):
    """Interpolate distant potentials, with a residual test on every value."""
    from scipy.linalg import interpolative

    nq, ncols = raw.shape
    if sketch is None or nq < 96 or not rtol:
        return None, raw, None, None, None
    center = q.mean(axis=0)
    distance2 = np.einsum("ij,ij->i", centers - center, centers - center)
    order = np.argsort(distance2, kind="stable")
    near_n = ncols - len(sketch)
    near, far = order[:near_n], order[near_n:]
    far_values = np.ascontiguousarray(raw[:, far])
    normed = far_values / scale[far]
    sampled = np.ascontiguousarray((normed @ sketch).T)
    rank, pivots, coeff = interpolative.interp_decomp(sampled, rtol * 0.12, rand=False)
    if rank == 0 or rank * (nq + len(far)) >= 0.72 * nq * len(far):
        return None, raw, None, None, None
    nodes = pivots[:rank]
    error = coeff.T @ normed[nodes]
    error -= normed[pivots[rank:]]
    rel = np.linalg.norm(error.ravel()) / max(np.linalg.norm(normed.ravel()), 1e-300)
    if not np.isfinite(rel) or rel > rtol:
        return None, raw, None, None, None
    interpolation = np.empty((nq, rank))
    interpolation[nodes] = np.eye(rank)
    interpolation[pivots[rank:]] = coeff.T
    inverse = np.empty(ncols, dtype=np.int32)
    inverse[order] = np.arange(ncols, dtype=np.int32)
    return (
        interpolation,
        np.ascontiguousarray(far_values[nodes]),
        np.ascontiguousarray(raw[:, near]),
        inverse,
        float(rel),
    )


def contract_potentials(cross, interpolation, far, near, inverse):
    if interpolation is None:
        return cross @ far
    return np.concatenate((cross @ near, (cross @ interpolation) @ far), axis=1)[:, inverse]


def host_delta(X, ids, phi, data):
    u, far, near, inverse, _ = data
    cross = X[ids].T @ phi.T
    np.square(cross, out=cross)
    return contract_potentials(cross, u, far, near, inverse)


def _jax_selected_update(X, raw, phi, interpolation, far, near, inverse, ao_ids, block):
    import jax
    import jax.numpy as jnp

    def accumulate(index, out):
        start = index * block
        zero = jnp.zeros_like(start)
        x = jax.lax.dynamic_slice(X, (zero, start), (X.shape[0], block))
        cross = jnp.square(x[ao_ids].T @ phi.T)
        delta = (
            cross @ far
            if interpolation is None
            else jnp.concatenate((cross @ near, (cross @ interpolation) @ far), axis=1)[:, inverse]
        )
        prev = jax.lax.dynamic_slice(out, (start, zero), delta.shape)
        return jax.lax.dynamic_update_slice(out, prev + delta, (start, zero))

    return jax.lax.fori_loop(0, X.shape[1] // block, accumulate, raw)


class Accumulator:
    """Keep X and the accumulated RHS on the device during each product slab."""

    def __init__(self, X, products, plan, gpu, saved=None, cached_x=None):
        self.X, self.plan, self.gpu = X, plan, gpu
        self.checked = gpu is None
        n, r = X.shape
        if gpu is None:
            self.raw = np.zeros((r, products)) if saved is None else np.array(saved, order="C")
        else:
            padded = gpu.bucket(r, plan.rows)
            self.dev_x = gpu.padded_array(X, (n, padded)) if cached_x is None else cached_x
            self.raw = (
                gpu.xp.zeros((padded, products), dtype=gpu.xp.float64)
                if saved is None
                else gpu.padded_array(saved, (padded, products))
            )
            gpu.ready((self.dev_x, self.raw))

    def rows(self, start, stop):
        a = self.raw[start:stop]
        return a if self.gpu is None else self.gpu.host(a)

    def update(self, ids, phi, data):
        if phi is None:
            return
        u, far, near, order, _ = data
        b, q = self.plan.rows, self.plan.points
        n, r = self.X.shape
        if self.gpu is None:
            for first in range(0, r, b):
                check_cancel()
                rows = slice(first, first + b)
                if u is None:
                    cross = self.X[ids, rows].T @ phi.T
                    np.square(cross, out=cross)
                    # Round each tile before adding it. Folding the existing
                    # accumulator into GEMM changes low-order bits that the
                    # two ill-conditioned fits can amplify in the Y entries.
                    if not hasattr(self, "increment"):
                        self.increment = np.empty((min(b, r), far.shape[1]))
                    delta = self.increment[: len(cross)]
                    np.matmul(cross, far, out=delta)
                    self.raw[rows] += delta
                else:
                    self.raw[rows] += host_delta(self.X[:, rows], ids, phi, data)
            return
        d = self.gpu
        # Bound padding on large active-AO sets while keeping a small shape cache.
        width = min(
            n,
            max(8, 1 << (len(ids) - 1).bit_length())
            if len(ids) < 2048
            else 1024 * ((len(ids) + 1023) // 1024),
        )
        active = np.zeros(width, dtype=np.int32)
        active[: len(ids)] = ids
        k = q if u is None else min(q, d.bucket(len(far), 32))
        if not self.checked:
            rows = np.linspace(0, r - 1, min(r, 32), dtype=np.int32)
            expected = d.host(self.raw[d.integer(rows)]) + host_delta(
                self.X[:, rows], ids, phi, data
            )
        self.raw = d.call(
            "selected_dual",
            _jax_selected_update,
            self.dev_x,
            self.raw,
            d.padded_array(phi, (q, width)),
            None if u is None else d.padded_array(u, (q, k)),
            d.padded_array(far, (k, far.shape[1])),
            None if near is None else d.padded_array(near, (q, near.shape[1])),
            None if order is None else d.integer(order),
            d.integer(active),
            b,
            static=(8,),
            donate=(1,),
        )
        if not self.checked:
            actual = d.host(self.raw[d.integer(rows)])
            check_projection(actual, expected)
            self.checked = True


def _cross_squared(x, phi):
    return (x.T @ phi.T) ** 2


def _cached_cross_squared(X, phi, active, start, block):
    import jax
    import jax.numpy as jnp

    x = jax.lax.dynamic_slice(X, (jnp.zeros_like(start), start), (X.shape[0], block))
    return (x[active].T @ phi.T) ** 2


def _matmul(a, b):
    return a @ b


class StreamedAccumulator:
    """Keep the RHS in host RAM and use bounded GPU matrix multiplies for each tile."""

    def __init__(self, X, products, plan, gpu, saved=None):
        self.X, self.plan, self.gpu = X, plan, gpu
        self.raw = np.zeros((X.shape[1], products)) if saved is None else np.array(saved, order="C")
        self.checked = False
        n, r = X.shape
        self.dev_x = gpu.padded_array(X, (n, gpu.bucket(r, plan.rows))) if plan.cache_x else None

    def rows(self, first, stop):
        return self.raw[first:stop]

    def update(self, ids, phi, data):
        if phi is None:
            return
        d, plan = self.gpu, self.plan
        n, sites = self.X.shape
        u, far, near, inverse, _ = data
        rows = np.linspace(0, sites - 1, min(sites, 32), dtype=int)
        if not self.checked:
            expected = self.raw[rows] + host_delta(self.X[:, rows], ids, phi, data)

        # Bound padding on large active-AO sets while keeping a small shape cache.
        width = min(
            n,
            max(8, 1 << (len(ids) - 1).bit_length())
            if len(ids) < 2048
            else 1024 * ((len(ids) + 1023) // 1024),
        )
        phi_device = d.padded_array(phi, (plan.points, width))
        # Upload potentials once per quadrature tile, then reuse them for every
        # row block. Cache collocation values as well when the full band fits.
        active = None
        if self.dev_x is not None:
            active = d.integer(np.pad(ids, (0, width - len(ids))))
        if u is None:
            interpolation = None
            channels = [(far, None, False, plan.points)]
        else:
            k = min(plan.points, d.bucket(u.shape[1], 32))
            interpolation = d.padded_array(u, (plan.points, k))
            order = np.argsort(inverse)
            channels = [
                (near, order[: near.shape[1]], False, plan.points),
                (far, order[near.shape[1] :], True, k),
            ]
        blocks = []
        for values, permutation, interpolated, height in channels:
            cols = min(plan.stream_cols, values.shape[1])
            if not cols:
                continue
            for j in range(0, values.shape[1], cols):
                sl = slice(j, min(j + cols, values.shape[1]))
                dest = sl if permutation is None else permutation[sl]
                blocks.append(
                    (
                        dest,
                        sl.stop - j,
                        interpolated,
                        d.padded_array(values[:, sl], (height, cols)),
                    )
                )

        for first in range(0, sites, plan.rows):
            check_cancel()
            stop = min(first + plan.rows, sites)
            if self.dev_x is None:
                x = d.padded_array(self.X[ids, first:stop], (width, plan.rows))
                cross = d.call("cross_squared", _cross_squared, x, phi_device)
            else:
                cross = d.call(
                    "cross_cached_x",
                    _cached_cross_squared,
                    self.dev_x,
                    phi_device,
                    active,
                    d.integer(first),
                    plan.rows,
                    static=(4,),
                )
            reduced = (
                None
                if interpolation is None
                else d.call("project_mm", _matmul, cross, interpolation)
            )
            out = self.raw[first:stop]
            for dest, used, interpolated, potential in blocks:
                tile = d.call("project_mm", _matmul, reduced if interpolated else cross, potential)
                out[:, dest] += d.host(tile)[: stop - first, :used]
        if not self.checked:
            check_projection(self.raw[rows], expected)
            self.checked = True


class ProjectionMismatch(CPUFallbackRequired):
    """An FP64 device contraction disagreed with its CPU check."""


def check_projection(actual, expected):
    error = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-300)
    if not np.isfinite(error) or error > 1e-10:
        raise ProjectionMismatch(f"GPU projection relative difference {error:.2e}")


def accumulator(X, products, plan, gpu, saved=None):
    if plan.shards > 1 and gpu is not None:
        from .projection_devices import ShardedAccumulator

        return ShardedAccumulator(X, products, plan, gpu, saved)
    cls = StreamedAccumulator if plan.stream_cols else Accumulator
    return cls(X, products, plan, gpu, saved)


@dataclass(frozen=True)
class TilePlan:
    device: str
    points: int  # q: dense quadrature points prepared together
    rows: int  # b: retained THC points in one matrix multiply
    products: int  # p: Coulomb products in one accumulated slab
    lookahead: int  # prepared tiles in addition to the one being contracted
    workers: int  # native shell tasks, each with one OpenMP thread
    host_bytes: int
    device_bytes: int
    compress: bool = True
    stream_cols: int = 0  # positive for host accumulation with bounded GPU tiles
    cache_x: bool = False  # retain the site band in streamed mode if it fits
    shards: int = 1
    window: int = 0
    staging: int = 0


def memory_for(n, r, q, b, p, device, lookahead, stream_cols=0, cache_x=False, shards=1):
    padded = math.ceil(r / b) * b
    prepare = q * (3 * n + 10 * p) + 2 * min(384, p) * p
    host = 8 * (2 * r * p + (1 + lookahead) * prepare + 3 * b * (q + p + n))
    if device == "cpu":
        return host, 0
    if stream_cols:
        # Weighted potentials and the AO values for this quadrature tile reside
        # on the device. The FP64 sum and checkpoints live on the host.
        device_words = 3 * q * (n + p + min(p, stream_cols) + q) + 3 * b * (
            n + q + min(p, stream_cols)
        )
        if cache_x:
            device_words += padded * n
            host += 8 * padded * n
    else:
        device_rows = math.ceil(math.ceil(r / shards) / b) * b
        device_words = device_rows * (n + p) + 4 * q * (n + p + b) + 4 * b * (n + p)
        host += 8 * padded * n  # contiguous, padded upload of one site band
    return host, 8 * device_words


def fit_plan(
    n,
    r,
    q,
    b,
    products,
    device,
    lookahead,
    workers,
    host,
    vram,
    stream_cols=0,
    cache_x=False,
    shards=1,
):
    """Find the largest admissible product count, then balance all traversals."""

    def sizes(p):
        return memory_for(n, r, q, b, p, device, lookahead, stream_cols, cache_x, shards)

    low, high = 0, products
    while low < high:
        mid = (low + high + 1) // 2
        h, g = sizes(mid)
        if h <= host and g <= vram:
            low = mid
        else:
            high = mid - 1
    if low == 0:
        return None
    p = math.ceil(products / math.ceil(products / low))
    h, g = sizes(p)
    return TilePlan(
        device,
        q,
        b,
        p,
        lookahead,
        workers,
        h,
        g,
        stream_cols=min(stream_cols, p),
        cache_x=cache_x,
        shards=shards,
    )


def candidate_plans(n, r, products, count, threads, host, vram):
    tiny = n <= 64 and r <= 1024 and products <= 256
    light = r <= 4096 and products <= 768
    # A serial and a pipelined CPU schedule cover different balances of shell
    # preparation and BLAS. Small fits favor directly contracting the potentials.
    serial = (min(2048, count), min(3072, r))
    piped = (min(1024, count), min(1536, r))
    options = [("cpu", 0, 1 if tiny else threads, *serial)]
    if not tiny and threads >= 2:
        options.append(("cpu", 1, max(1, threads // 2), *piped))
    if vram:
        overlap = int(threads >= 2)
        options.append(("gpu", overlap, max(1, threads - overlap), *piped))
        if not tiny:
            options.append(("gpu", overlap, max(1, threads - overlap), *serial))
    if not light and count > 2048:
        for name, available in (("cpu", host), ("gpu", vram)):
            if not available:
                continue
            q = min(count, max(2048, min(8192, int(available // (64 * (n + products))))))
            b = min(r, max(3072, min(16384, int(math.sqrt(available / 128)))))
            q = min(count, max(1, 256 * (q // 256)))
            b = min(r, max(1, 256 * (b // 256)))
            team = max(1, threads - 1) if name == "gpu" else max(1, threads // 2)
            options.append((name, int(threads > 1), team, q, b))
    candidates = []
    compressed_families = set()
    for device, overlap, team, q, b in options:

        def fit(columns, cache_x=False):
            return fit_plan(
                n,
                r,
                q,
                b,
                products,
                device,
                overlap,
                team,
                host,
                vram,
                columns,
                cache_x,
            )

        resident = fit(0)
        layouts = [resident]
        if device == "gpu" and (
            resident is None or resident.products < products or 8 * r * (n + products) > vram / 3
        ):
            columns = min(products, max(1, vram // (64 * (3 * b + 3 * q))))
            cached = fit(columns, cache_x=True)
            plain = fit(columns)
            if cached is not None:
                layouts.append(cached)
            if cached is None or (plain and plain.products > cached.products):
                layouts.append(plain)
        for layout in layouts:
            if layout is None:
                continue
            dense = replace(layout, compress=False)
            if dense not in candidates:
                candidates.append(dense)
            family = device, bool(layout.stream_cols)
            if (
                not light
                and family not in compressed_families
                and layout.products >= 384
                and q >= 128
            ):
                candidates.append(replace(layout, compress=True))
                compressed_families.add(family)
    if not any(p.device == "cpu" for p in candidates):
        # Retain a bounded CPU path for low-memory jobs.
        q, b = min(256, count), min(256, r)
        while True:
            plan = fit_plan(n, r, q, b, products, "cpu", 0, threads, host, 0)
            if plan is not None:
                candidates.append(replace(plan, compress=False))
                break
            if q == b == 1:
                raise MemoryError("Insufficient host memory for one THC projection column.")
            q, b = (q + 1) // 2, (b + 1) // 2
    return candidates


def plan_description(plan):
    mode = (
        "streamed GPU" if plan.stream_cols else ("resident GPU" if plan.device == "gpu" else "CPU")
    )
    micro = (
        f", device columns={plan.stream_cols}, X cached={plan.cache_x}" if plan.stream_cols else ""
    )
    return (
        f"{mode}, q={plan.points}, site rows={plan.rows}, products={plan.products}{micro}, "
        f"GPU shards={plan.shards if plan.device == 'gpu' else 0}, shell workers={plan.workers}, BLAS={blas_threads(plan)}, prefetch={plan.lookahead}, compress={plan.compress}"
    )


def balanced_strips(source, workers):
    # For the PySCF fallback, distribute expensive contracted shells first.
    bins = [[] for _ in range(workers)]
    load = np.zeros(workers)

    def cost(strip):
        i, _, j, k = strip.shells
        return (
            strip.capacity
            * source.mol.bas_nprim(i)
            * sum(source.mol.bas_nprim(s) for s in range(j, k))
        )

    for strip in sorted(source.strips, key=cost, reverse=True):
        slot = int(load.argmin())
        bins[slot].append(strip)
        load[slot] += cost(strip)
    return bins


def blas_threads(plan):
    if plan.device == "cpu" and plan.lookahead:
        return max(1, runtime.CPU_THREADS - plan.workers)
    return plan.workers


@contextmanager
def projection_workers(plan):
    from contextlib import ExitStack

    # All shell tasks run single-threaded native integrals. Only the producer
    # uses the shell pool. BLAS limits are process-wide, so set them once here.
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=blas_threads(plan), user_api="blas"))
        shells = stack.enter_context(
            ThreadPoolExecutor(max_workers=plan.workers, initializer=lambda: lib.num_threads(1))
        )
        ahead = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if plan.lookahead else None
        yield shells, ahead


class PrepareTile:
    """One ordered CPU producer; its shell pool writes disjoint product columns."""

    def __init__(self, mol, pairs, scale, x_max, plan, cfg, executor, near_fraction=0.25):
        self.source = ProductIntegrals(mol, pairs)
        self.centers = product_centers(mol, pairs)
        self.scale, self.x_max, self.plan, self.cfg = scale, x_max, plan, cfg
        self.executor = executor
        self.groups = balanced_strips(self.source, min(plan.workers, len(self.source.strips)))

        def make_sketch(fraction):
            far = len(pairs) - math.ceil(fraction * len(pairs))
            return np.random.default_rng(SEED).standard_normal((far, min(384, far)))

        eligible = (
            plan.compress and len(pairs) >= 384 and plan.points >= 128 and cfg.potential_rtol > 0
        )
        self.sketch = make_sketch(near_fraction) if eligible else None
        self.control_sketch = make_sketch(0.25) if eligible and near_fraction != 0.25 else None

    def __call__(self, points, weights):
        t = time.perf_counter()
        with lib.with_omp_threads(self.plan.workers):
            ao = dft.numint.eval_ao(self.source.mol, points)
        ids = screened_quadrature_aos(ao, self.x_max, self.cfg.dual_ao_rtol)
        if not len(ids):
            return (
                ids,
                None,
                (None, None, None, None, None),
                time.perf_counter() - t,
                0.0,
            )
        phi = np.ascontiguousarray(ao[:, ids])
        v = np.empty((len(points), len(self.scale)), order="F")
        tabulate_product_potentials(self.source, points, v, self.executor, self.groups)
        v *= weights[:, None]
        mid = time.perf_counter()
        if self.sketch is None or len(points) < 96:
            return ids, phi, (None, v, None, None, None), mid - t, 0.0
        data = compress_far_potentials(
            v, self.scale, self.centers, points, self.sketch, self.cfg.potential_rtol
        )
        if data[0] is None and self.control_sketch is not None:
            data = compress_far_potentials(
                v,
                self.scale,
                self.centers,
                points,
                self.control_sketch,
                self.cfg.potential_rtol,
            )
        return ids, phi, data, mid - t, time.perf_counter() - mid


def projection_trial(plan, mol, X, basis, points, weights, cfg, x_max, gpu, full=False):
    """Time representative inputs, or verify one update with full production buffers."""
    r = X.shape[1]
    sample = r if full or r <= 4096 else min(r, 2 * plan.rows * plan.shards)
    trial_x = (
        X if sample == r else np.ascontiguousarray(X[:, np.linspace(0, r - 1, sample, dtype=int)])
    )
    c = min(plan.products, len(basis.pairs))
    with projection_workers(plan) as (shells, ahead):
        prepare = PrepareTile(
            mol, basis.pairs[:c], basis.scale[:c], x_max, plan, cfg, shells, 0.125
        )
        acc = accumulator(trial_x, c, plan, gpu)
        estimates = []
        for frac in (0.31, 0.73, 0.0):
            q = plan.points
            start = min(int(frac * len(points)) // q * q, len(points) - q)
            pt, wt = points[start : start + q], weights[start : start + q]
            inputs = prepare(pt, wt)
            if inputs[1] is None:
                continue
            acc.update(*inputs[:3])  # synchronized JIT, allocation and CPU check
            if full:
                return True
            # Time the actual producer/consumer pair, including queueing, transfer,
            # FP64 contraction and the synchronization in update(). Scale only the
            # unmeasured site rows in large fits; printed rates then remain estimates.
            t = time.perf_counter()
            next_tile = ahead.submit(prepare, pt, wt) if ahead is not None else None
            acc.update(*inputs[:3])
            contract = time.perf_counter() - t
            prepared = next_tile.result() if next_tile is not None else inputs
            if next_tile is None:
                elapsed = prepared[3] + prepared[4] + contract * r / sample
            else:
                observed = time.perf_counter() - t
                elapsed = max(observed, contract * r / sample)
            estimates.append(elapsed / q * math.ceil(len(basis.pairs) / c))
            if len(estimates) == 2:
                break
    return False if full else (1 / float(np.median(estimates)) if estimates else 0.0)


def bounded_plan(plan, X, products, host, vram):
    """Use a proven working shape when fewer products remain or available memory changes."""
    n, r = X.shape
    fit = fit_plan(
        n,
        r,
        plan.points,
        min(r, plan.rows),
        min(products, plan.products),
        plan.device,
        plan.lookahead,
        plan.workers,
        host,
        vram,
        plan.stream_cols,
        plan.cache_x,
        plan.shards,
    )
    return replace(fit, compress=plan.compress) if fit is not None else None


def smaller_gpu_plan(plan, products):
    """Shrink sites, product columns and quadrature work while retaining each host panel."""
    if plan.shards > 1:
        return replace(
            plan,
            shards=1,
            cache_x=False,
            stream_cols=min(products, 1024),
            rows=min(plan.rows, 1536),
            points=min(plan.points, 1024),
        )
    if not plan.stream_cols:
        return replace(
            plan,
            rows=min(1536, plan.rows),
            points=min(1024, plan.points),
            stream_cols=min(1024, products),
            cache_x=True,
        )
    if plan.cache_x:
        return replace(plan, cache_x=False)
    if plan.rows <= 128 and plan.points <= 64 and plan.stream_cols <= 64:
        return None

    def half(x, floor):
        return min(x, max(floor, (x + 1) // 2))

    return replace(
        plan,
        rows=half(plan.rows, 128),
        points=half(plan.points, 64),
        stream_cols=half(plan.stream_cols, 64),
    )


def tune_projection(mol, X, basis, points, weights, cfg, policy, gpu, folder, key, x_max):
    host, vram = resource_limits(policy, gpu)
    count = len(basis.pairs)
    from .worksets import gpu_engines

    visible = gpu_engines(gpu, policy) if gpu else []
    shared_vram = min((e.space for e in visible), default=0)
    machine = cache_key(
        "representative-pipeline-wide-v4",
        [e.label for e in visible],
        runtime.CPU_THREADS,
        platform.node(),
        tuple(X.shape),
        len(points),
        pyscf_version,
        np.__version__,
        gpu.device if gpu else None,
        gpu.version if gpu else None,
        potentials.POTENTIAL_ENGINE,
        cfg.gpu_memory_fraction,
        cfg.gpu_reserve_gib,
    )
    path = folder / "tile_plan.json"
    last = read_json(path) if path.is_file() else {}
    old_vram = last.get("gpu_budget", 0)
    similar_capacity = abs(vram - old_vram) <= max(256 * 2**20, 0.10 * vram)
    same_machine = (
        last.get("machine") == machine
        and similar_capacity
        and abs(host - last.get("host_budget", 0)) <= max(256 * 2**20, 0.15 * host)
    )
    say(
        f"Projection budget {host / GIB:.2f} GiB host, {vram / GIB:.2f} GiB GPU, "
        f"{runtime.CPU_THREADS} allocated CPU threads."
    )
    # A successful fallback is relevant after an interruption, even if the
    # remaining list of products has changed. Recheck it against today's memory.
    if same_machine and (last.get("recovered") or last.get("request") == key):
        previous_plan = TilePlan(**last["plan"])
        previous = bounded_plan(
            previous_plan, X, count, host, shared_vram if previous_plan.shards > 1 else vram
        )
        cpu = bounded_plan(TilePlan(**last["cpu_plan"]), X, count, host, 0)
        if previous is not None and cpu is not None:
            say("Resume measured schedule: " + plan_description(previous))
            return previous, cpu, last

    candidates = candidate_plans(*X.shape, count, len(points), runtime.CPU_THREADS, host, vram)
    if len(visible) > 1 and X.shape[1] > 1024:
        shapes = {
            (p.points, p.rows, p.lookahead, p.workers) for p in candidates if p.device == "gpu"
        }
        for q, b, ahead, workers in sorted(shapes):
            shards = min(len(visible), max(1, math.ceil(X.shape[1] / b)))
            if shards < 2:
                continue
            p = fit_plan(
                *X.shape, q, b, count, "gpu", ahead, workers, host, shared_vram, shards=shards
            )
            if p is not None:
                candidates.append(replace(p, compress=False))
                if count >= 384:
                    candidates.append(p)
    tests = []
    for plan in candidates:
        check_cancel()
        d = gpu if plan.device == "gpu" else None
        try:
            rate = projection_trial(plan, mol, X, basis, points, weights, cfg, x_max, d)
        except Exception as exc:
            if d is None or not (gpu_oom_error(exc) or isinstance(exc, CPUFallbackRequired)):
                raise
            say(f"Reject pilot {plan_description(plan)} ({exc})")
            rate = 0
        if rate:
            tests.append(dict(plan=asdict(plan), points_per_s=rate))
            say(f"Pilot {plan_description(plan)} | estimated {rate:,.0f} quadrature points/s")
        else:
            gc.collect()

    tests.sort(key=lambda t: t["points_per_s"], reverse=True)
    cpu = next((TilePlan(**t["plan"]) for t in tests if t["plan"]["device"] == "cpu"), None)
    if cpu is None:
        raise RuntimeError("No CPU projection pilot evaluated a nonzero quadrature tile.")
    winner = cpu
    ranked = tests.copy()
    tried = {TilePlan(**trial["plan"]) for trial in tests}
    rejected = []
    while ranked:
        trial = ranked.pop(0)
        plan = TilePlan(**trial["plan"])
        if plan.device == "cpu":
            winner = plan
            break
        # Verify the entire padded band, including the first compiled update.
        say("Checking full production buffers: " + plan_description(plan))
        try:
            verified = projection_trial(
                plan, mol, X, basis, points, weights, cfg, x_max, gpu, full=True
            )
        except Exception as exc:
            if not (gpu_oom_error(exc) or isinstance(exc, CPUFallbackRequired)):
                raise
            verified = False
            retry_memory = not isinstance(exc, ProjectionMismatch)
            rejected.append(dict(plan=asdict(plan), reason=str(exc)))
            say(f"Production-size pilot rejected ({exc})")
        else:
            retry_memory = False
        if verified:
            winner = plan
            break
        gc.collect()
        if not retry_memory:
            continue
        # Try a narrower resident RHS if it was large, then bounded GPU tiles.
        # Score each new shape with its actual number of product traversals.
        smaller = [smaller_gpu_plan(plan, count)]
        if not plan.stream_cols and plan.products > 64:
            target = math.ceil(count / (2 * math.ceil(count / plan.products)))
            smaller.append(bounded_plan(plan, X, target, host, vram))
        for option in smaller:
            if option is None:
                continue
            option = bounded_plan(option, X, count, host, vram)
            if option is None or option in tried:
                continue
            tried.add(option)
            try:
                rate = projection_trial(option, mol, X, basis, points, weights, cfg, x_max, gpu)
            except Exception as exc:
                if not (gpu_oom_error(exc) or isinstance(exc, CPUFallbackRequired)):
                    raise
                say(f"Smaller GPU pilot rejected ({exc})")
                continue
            if rate:
                result = dict(plan=asdict(option), points_per_s=rate)
                tests.append(result)
                ranked.append(result)
                say(f"Pilot {plan_description(option)} | estimated {rate:,.0f} quadrature points/s")
        ranked.sort(key=lambda t: t["points_per_s"], reverse=True)
    info = dict(
        machine=machine,
        request=key,
        plan=asdict(winner),
        cpu_plan=asdict(cpu),
        pilots=tests,
        host_budget=host,
        gpu_budget=vram,
        recovered=bool(rejected),
        rejected_production_shapes=rejected,
    )
    atomic_json(path, info)
    say("Selected " + plan_description(winner))
    return winner, cpu, info
