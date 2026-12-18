"""Left-looking tiled grid Cholesky. Keep each Schur accumulator in place."""

import gc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import linalg

from . import runtime, storage
from .worksets import TileCache, length, prefetch, select_engines


def gram(a, b):
    return (a.T @ b) ** 2


def schur(c, a, b):
    return c - a @ b.T


def shift_diag(c, ridge):
    import jax.numpy as jnp

    i = jnp.arange(c.shape[0])
    return c.at[i, i].add(ridge)


def trsm(diag, c):
    from jax.scipy.linalg import solve_triangular

    return solve_triangular(diag, c.T, lower=True).T


def potrf(c):
    import jax

    return jax.lax.linalg.cholesky(c, symmetrize_input=False)


def factor(x, folder, parts, shift, policy, gpu):
    import errno
    import shutil

    from .linear import diagonal_chol, tile_valid, tilefile

    n, r = x.shape
    w = length(parts[0])
    missing = sum(
        8 * length(si) * length(sj) + 4096
        for i, si in enumerate(parts)
        for j, sj in enumerate(parts[: i + 1])
        if not tile_valid(tilefile(folder, i, j), si, sj)
    )
    free = shutil.disk_usage(folder).free
    runtime.say(
        f"Cholesky needs {missing / 2**30:.2f} GiB of new tiles | disk free {free / 2**30:.2f} GiB"
    )
    if missing > free:
        raise OSError(
            errno.ENOSPC,
            f"Need {(missing - free) / 2**30:.1f} GiB more for factor tiles in {folder}.",
        )
    a = x[: min(n, 2048), : min(w, 1024)]
    engines, speeds = select_engines(gpu, policy, a.T, a, share_cpu=len(parts) >= 6)
    teams = len(engines)
    room = policy.host_budget()
    cols = TileCache(max(0, int(0.85 * room) - 8 * teams * (8 * w * w + 3 * w * n)))

    def read(key):
        i, j = key
        return cols.get(
            key,
            8 * length(parts[i]) * length(parts[j]),
            lambda: np.array(storage.array(tilefile(folder, i, j)), order="F", copy=True),
        )

    # The host cache is owned by a single reader. Each accelerator owns its private cache.
    import threading

    lock = threading.Lock()

    def get(key):
        with lock:
            return read(key)

    xcaches, lcaches = [], []
    for e in engines:
        free = max(0, int(0.88 * e.space) - 8 * (9 * w * w + 3 * n * w))
        xcaches.append(TileCache(min(x.nbytes, free)))
        lcaches.append(TileCache(max(0, free - xcaches[-1].capacity)))

    def one(i, j, idx):
        e, xc, lc = engines[idx], xcaches[idx], lcaches[idx]

        def xp(ii):
            host = x[:, parts[ii]]
            return xc.get(ii, host.nbytes, lambda: e.put(host)) if e.device is not None else host

        def lp(key, host):
            return lc.get(key, host.nbytes, lambda: e.put(host)) if e.device is not None else host

        c = e.run(gram, xp(i), xp(j))
        if e.device is None:
            c = np.asfortranarray(c)

        def pair(t):
            a = get((i, t))
            return (a, a) if i == j else (a, get((j, t)))

        if j:
            with prefetch(range(j), pair) as sequence:
                for t, (a, b) in sequence:
                    da = lp((i, t), a)
                    db = da if i == j else lp((j, t), b)
                    if e.device is None:
                        c = linalg.blas.dgemm(-1.0, a, b, beta=1.0, c=c, trans_b=1, overwrite_c=1)
                    else:
                        c = e.run(schur, c, da, db, donate=(0,))
                        if t % 2 == 1:
                            e.ready(c)
        if i == j:
            if e.device is None:
                ids = np.diag_indices_from(c)
                c[ids] += shift
                value = diagonal_chol(c)
            else:
                value = e.host(e.run(potrf, e.run(shift_diag, c, shift, donate=(0,))))
            if not np.isfinite(value.diagonal()).all() or np.any(value.diagonal() <= 0):
                raise ArithmeticError(f"Grid Cholesky failed in diagonal block {i}.")
        else:
            d = get((j, j))
            value = (
                linalg.solve_triangular(d, c.T, lower=True, check_finite=False).T
                if e.device is None
                else e.host(e.run(trsm, lp((j, j), d), c))
            )
        storage.atomic_npy(tilefile(folder, i, j), value)

    def commit(i, j, idx):
        # A memory miss in one tile should not move an entire long factorization to CPU.
        for attempt in range(3):
            try:
                one(i, j, idx)
                return
            except Exception as exc:
                if engines[idx].device is None or not runtime.gpu_oom_error(exc) or attempt == 2:
                    raise
                runtime.say(f"Cholesky tile ({i},{j}) | reducing cache on {engines[idx].label}")
            for cache in (lcaches[idx], xcaches[idx]):
                cache.resize(cache.capacity // 2 if attempt == 0 else 0)
            gc.collect()

    fastest = int(np.argmax(speeds))
    with ThreadPoolExecutor(max_workers=teams) as pool:
        for j in range(len(parts)):
            runtime.check_cancel()
            if not tile_valid(tilefile(folder, j, j), parts[j], parts[j]):
                commit(j, j, fastest)
            # Each column is a barrier. Independent subdiagonal tiles are taken
            # by the next free accelerator or CPU BLAS team.
            todo = [
                i
                for i in range(j + 1, len(parts))
                if not tile_valid(tilefile(folder, i, j), parts[i], parts[j])
            ]
            if j % 2:
                todo.reverse()
            pending = iter(todo)

            def consume(idx):
                while True:
                    with lock:
                        i = next(pending, None)
                    if i is None:
                        return
                    runtime.check_cancel()
                    commit(i, j, idx)

            order = sorted(range(teams), key=lambda i: -speeds[i])
            tasks = [pool.submit(consume, idx) for idx in order[: len(todo)]]
            for task in tasks:
                task.result()
            runtime.progress_update(
                "chol_column",
                f"Grid Cholesky column {j + 1}/{len(parts)}",
                force=j + 1 == len(parts),
            )
    return [e.label for e in engines]
