"""Independent dense checks on tiny FP64 inputs, using the actual visible devices."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import lib
from scipy import linalg
from threadpoolctl import threadpool_limits

from gthc._core import block_solve, linear, runtime, tiles
from gthc._core.worksets import Engine, TileCache, distribute, gpu_engines, slices

from . import timing as apply
from . import z_store


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def check(output, execution, host_fraction, gpu_fraction, threads, benchmark_jk=False):
    runtime.JAX_CACHE_DIRECTORY = Path(output) / "jax_cache"
    runtime.cfg = runtime.FitSettings(
        cpu_memory_fraction=host_fraction, gpu_memory_fraction=gpu_fraction
    )
    policy = runtime.RESOURCE_POLICY = runtime.ResourcePolicy(runtime.cfg)
    runtime.CPU_THREADS = threads
    lib.num_threads(threads)
    primary = runtime.open_gpu(execution, policy)
    devices = gpu_engines(primary, policy)
    rng = np.random.default_rng(3245)
    n, r, k, p, b = 9, 23, 11, 3, 5
    x = rng.normal(size=(n, r))
    x /= np.linalg.norm(x, axis=0)
    rows = slices(r, b)
    if benchmark_jk:
        y, c = rng.normal(size=(r, k)), rng.normal(size=(n, p))
        ch = rng.normal(size=(2, 1, n, n))
        ch = (ch + ch.swapaxes(-1, -2)) / 2
        a = np.einsum("ig,jg,gk->ijk", x, x, y, optimize=True)
        eri = np.einsum("ija,lma->ijlm", a, a, optimize=True)
        for sign, grp in zip((-1, 1), ch):
            eri += sign * np.einsum("aij,alm->ijlm", grp, grp)
        d = 2 * c @ c.T
        ref = (np.einsum("ijlm,lm->ij", eri, d), np.einsum("iljm,lm->ij", eri, d))
        z = z_store.PackedZ(r, b)
        z.data = np.empty(z.words)
        for i, s in enumerate(z.rows):
            for j in range(i, len(z.rows)):
                z.block(i, j)[:] = y[s] @ y[z.rows[j]].T
    g = (x.T @ x) ** 2 + np.eye(r) * 1e-10
    ell = linalg.cholesky(g, lower=True)
    h = rng.normal(size=(r, k))
    target = linalg.cho_solve((ell, True), h)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i, s in enumerate(rows):
            for j, t in enumerate(rows[: i + 1]):
                np.save(linear.tilefile(folder, i, j), ell[s, t])
        for group in [[Engine()]] + ([devices] if devices else []):
            group = group[: min(len(rows), k)]
            lab = ", ".join(e.label for e in group)
            errors = {}
            if benchmark_jk:
                owners = apply.row_owners(z.rows, [1.0] * len(group))
                for kind, f in [("y", y), ("z", z)]:
                    arms = [
                        apply.Arm(e, own, x, f, kind, b, p, ch) for e, own in zip(group, owners)
                    ]
                    built = apply.reduce_results(
                        [arm.compute(c, ch, True, True, i == 0) for i, arm in enumerate(arms)]
                    )
                    for op, m, exact in zip(("J", "K"), built, ref):
                        errors[f"{op}({kind.upper()})"] = relative(m, exact)
            widths = distribute(k, [k] * len(group), [1.0] * len(group))
            result = np.empty_like(h)
            clocks = dict(rhs_stage_s=0.0, substitution_wall_s=0.0, return_and_store_s=0.0)
            lower = block_solve.Lower(folder, dict(r=r, block=b, mode="out-of-core"))
            block_solve.blocked_panel(
                lower, h, result, 0, widths, group, [TileCache(2**20) for _ in group], clocks
            )
            errors["grid solve"] = relative(result, target)
            phi, far = rng.normal(size=(8, n)), rng.normal(size=(8, k))
            ids, packet = np.arange(n), (None, far, None, None, None)
            if group[0].device is None:
                projected = tiles.host_delta(x, ids, phi, packet)
            else:
                plan = tiles.TilePlan("gpu", 8, 4, k, 0, 1, 0, 0, False, shards=len(group))
                acc = tiles.accumulator(x, k, plan, primary)
                acc.update(ids, phi, packet)
                projected = acc.rows(0, r)
            exact = np.einsum("gq,qk->gk", (x.T @ phi.T) ** 2, far)
            errors["projection"] = relative(projected, exact)
            runtime.say(lab + " | " + ", ".join(f"{s} {e:.2e}" for s, e in errors.items()))
            if not all(np.isfinite(v) and v < 1e-10 for v in errors.values()):
                raise ArithmeticError("Small dense reference check failed.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", choices=("auto", "cpu"), default="cpu")
    args = parser.parse_args()
    with TemporaryDirectory() as folder, threadpool_limits(limits=2, user_api="blas"):
        check(folder, args.execution, 0.95, 1.0, 2, benchmark_jk=True)
