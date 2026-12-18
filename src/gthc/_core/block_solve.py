"""Solve (G + shift I)Y = H with reusable lower tiles and resident RHS blocks."""

import gc
import shutil
import threading
import time
from pathlib import Path

import numpy as np
from scipy import linalg

from . import runtime, storage
from .runtime import GIB
from .worksets import (
    Engine,
    TileCache,
    backward,
    balanced_width,
    distribute,
    forward,
    io_counts,
    io_delta,
    length,
    prefetch,
    select_engines,
    slices,
    subtract,
    subtract_t,
)


def stamp(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


class Lower:
    def __init__(self, folder, cfg):
        self.cfg, self.r = cfg, cfg["r"]
        self.rows = slices(self.r, cfg["block"])
        self.dense = None
        if cfg["mode"] == "in-core":
            path = folder / "dense.npy"
            self.dense = storage.array(path)
            self.identity = stamp(path)
        else:
            from .linear import tilefile

            self.files = {
                (i, j): tilefile(folder, i, j) for i in range(len(self.rows)) for j in range(i + 1)
            }
            self.identity = storage.cache_key([stamp(p) for p in self.files.values()])
        self.lock = threading.Lock()
        self.loaded_bytes = 0
        self.read_s = 0.0
        self.cache = TileCache(0)

    def block(self, key):
        i, j = key
        si, sj = self.rows[i], self.rows[j]
        size = 8 * length(si) * length(sj)

        def read():
            start = time.perf_counter()
            source = (
                self.dense[si, sj] if self.dense is not None else storage.array(self.files[key])
            )
            owned = np.array(source, order="F", copy=True)
            self.read_s += time.perf_counter() - start
            self.loaded_bytes += size
            return owned

        with self.lock:
            return self.cache.get(key, size, read)

    def order(self):
        for i in range(len(self.rows)):
            for j in range(i + 1):
                yield i, j
        # Solve the diagonal row first, then scatter its contribution to earlier rows.
        # This visits L in the exact reverse of the forward pass, reusing the hot tail.
        for i in reversed(range(len(self.rows))):
            for j in range(i, -1, -1):
                yield i, j


def column_input(path, rhs, width, host, output):
    """Convert a C-order RHS only for repeated passes and when scratch permits it."""
    if rhs.flags.f_contiguous or width >= rhs.shape[1]:
        return rhs, "F" if rhs.flags.f_contiguous else "C (one pass)"
    if rhs.nbytes <= host // 3:
        return np.array(rhs, order="F", copy=True), "C to F in RAM"
    dest = output.with_name(output.stem + "_rhs_F.npy")
    token = storage.cache_key("rhs-column-copy-v1", str(path.resolve()), stamp(path), rhs.shape)
    meta = (
        storage.read_json(dest.with_suffix(".json")) if dest.with_suffix(".json").is_file() else {}
    )
    if meta.get("signature") == token and meta.get("completed") == rhs.shape[0] and dest.exists():
        return storage.array(dest), "F scratch"
    # Reserve space for the output that is currently a sparse mapping. Its full
    # size may still be missing from df while no columns have been written.
    st = output.stat() if output.is_file() else None
    allocated = getattr(st, "st_blocks", 0) * 512 if st else 0
    spare = shutil.disk_usage(output.parent).free - max(0, rhs.nbytes - allocated)
    if dest.is_file():
        spare += getattr(dest.stat(), "st_blocks", 0) * 512
    if rhs.nbytes + (1 << 20) > spare:
        runtime.say("RHS remains row-major. Reading bounded row blocks from the original file.")
        return rhs, "C streamed"
    try:
        other, done = storage.resumable_matrix(dest, rhs.shape, token, axis=0, order="F")
    except OSError as exc:
        import errno

        if exc.errno != errno.ENOSPC:
            raise
        return rhs, "C streamed"
    # Read each source row once. Wide destination stripes keep writes sequential within columns.
    rows = balanced_width(len(rhs), max(1, host // (32 * rhs.shape[1])))
    for i in range(done, len(rhs), rows):
        runtime.check_cancel()
        s = slice(i, min(i + rows, len(rhs)))
        other[s] = np.array(rhs[s], order="C", copy=True)
        storage.commit_matrix(dest, other, token, s.stop)
    return other, "F scratch"


def plan_widths(lower, k, engines, rates, host, shrink):
    b, r = length(lower.rows[0]), lower.r
    caps = []
    for eng in engines:
        # One resident RHS, diagonal workspace, two factor reads in flight and BLAS temporaries.
        space = int(0.86 * host) if eng.device is None else eng.space
        reserve = 8 * (6 * b * b) + min(space // 25, 512 * 2**20)
        cap = max(0, int((space - reserve) * shrink // (8 * (r + 6 * b))))
        # Each native call works on a block; the full RHS may exceed 32-bit offsets.
        cap = min(cap, (2**31 - 1) // b, max(1, host // (48 * b)))
        # Beyond a device's balanced share another pass can outperform waiting for a
        # saturated CPU. Restrict the host team's share to the warmed throughput ratio.
        if eng.device is None and caps and sum(caps):
            fair = int(sum(caps) * rates[-1] / sum(rates[:-1]))
            cap = min(cap, max(1, fair))
        caps.append(min(k, cap))
    if not sum(caps):
        return [0] * len(caps)
    return distribute(balanced_width(k, sum(caps)), caps, rates)


def store(states, rows, target, clocks, out=None, key=None, write_bytes=256 * 2**20):
    # Each write covers complete, contiguous Fortran columns. Transpose in bounded
    # pieces and advance the atomic marker only after the whole stripe is on disk.
    width = max(1, write_bytes // (8 * len(target)))
    for eng, h, columns, _ in states:
        for j in range(columns.start, columns.stop, width):
            runtime.check_cancel()
            end = min(columns.stop, j + width)
            local = slice(j - columns.start, end - columns.start)
            t = time.perf_counter()
            runtime.progress_update(
                "return_y",
                f"Returning {eng.label} columns {j + 1:,}–{end:,}",
                force=j == columns.start,
            )
            stripe = np.empty((len(target), end - j), order="F")
            for s, part in zip(rows, h):
                stripe[s] = eng.host(part[:, local])
            if not np.isfinite(stripe).all():
                raise ArithmeticError("Nonfinite triangular solution.")
            target[:, j:end] = stripe
            del stripe
            clocks["return_and_store_s"] += time.perf_counter() - t
            if out is not None:
                t = time.perf_counter()
                runtime.progress_update(
                    "flush_y",
                    f"Flushing {out.name} through column {end:,}",
                    force=j == columns.start,
                )
                storage.commit_matrix(out, target, key, end)
                clocks["flush_s"] += time.perf_counter() - t
                runtime.progress_update(
                    "commit_y",
                    f"Committed {end:,}/{target.shape[1]:,} columns of {out.name}",
                    force=j == columns.start or end == columns.stop,
                )
        h.clear()


def blocked_panel(
    lower,
    source,
    target,
    first,
    widths,
    engines,
    device_caches,
    clocks,
    out=None,
    key=None,
    write_bytes=256 * 2**20,
    extra=None,
):
    """A column group stays on its device for both triangular substitutions."""
    rows = lower.rows
    states = []
    offset = first
    start = time.perf_counter()
    for eng, width, cache in zip(engines, widths, device_caches):
        if not width:
            continue
        columns = slice(offset, offset + width)
        h = []
        for s in rows:
            runtime.check_cancel()
            panel = np.array(
                source[s, columns], order="F" if eng.device is None else "C", copy=True
            )
            h.append(eng.put(panel))
            if eng.device is not None and len(h) % 2 == 0:
                eng.ready(h[-1])
            del panel
            runtime.progress_update(
                "stage_y", f"{eng.label} loaded {s.stop:,}/{len(source):,} RHS rows"
            )
        eng.ready(h[-1])
        states.append((eng, h, columns, cache))
        offset += width
    if extra is not None:
        probes, w, wkey = extra
        h = [np.array(probes[s], order="F", copy=True) for s in rows]
        states.append((Engine(), h, slice(0, w.shape[1]), None))
        runtime.say(f"Sharing this factor sweep with {w.shape[1]} fragment solves.")
    clocks["rhs_stage_s"] += time.perf_counter() - start

    total = len(rows) * (len(rows) + 1) // 2
    t = time.perf_counter()

    def maybe_read(key):
        # A tile already held on every participating GPU needs no host/disk load.
        if all(eng.device is not None and key in cache.items for eng, _, _, cache in states):
            return None
        return lower.block(key)

    with prefetch(lower.order(), maybe_read) as sequence:
        for step, ((i, j), tile) in enumerate(sequence):
            runtime.check_cancel()
            back = step >= total
            dest, previous = (j, i) if back else (i, j)
            for eng, h, _, cache in states:
                if eng.device is None:
                    if i == j:
                        h[dest] = linalg.blas.dtrsm(
                            1.0, tile, h[dest], lower=1, trans_a=int(back), overwrite_b=1
                        )
                    else:
                        h[dest] = linalg.blas.dgemm(
                            -1.0,
                            tile,
                            h[previous],
                            beta=1.0,
                            c=h[dest],
                            trans_a=int(back),
                            overwrite_c=1,
                        )
                else:
                    size = 8 * length(rows[i]) * length(rows[j])
                    lt = cache.get(
                        (i, j), size, lambda: eng.put(lower.block((i, j)) if tile is None else tile)
                    )
                    if i == j:
                        h[dest] = eng.run(backward if back else forward, lt, h[dest])
                    else:
                        h[dest] = eng.run(
                            subtract_t if back else subtract, h[dest], lt, h[previous], donate=(0,)
                        )
            # Submit to all GPUs before waiting. CPU BLAS runs concurrently with the queued kernels.
            if step % 2 == 1 or i == j:
                for eng, h, _, _ in states:
                    eng.ready(h[dest])
            if i == j:
                runtime.progress_update(
                    "rhs_rows",
                    f"{'Backward' if back else 'Forward'} solve, block {dest + 1}/{len(rows)}, columns {first + 1:,}–{offset:,}",
                )
    clocks["substitution_wall_s"] += time.perf_counter() - t
    if extra is not None:
        probe_state = states.pop()
        store([probe_state], rows, w, clocks, Path(w.filename), wkey, write_bytes)
    store(states, rows, target, clocks, out, key, write_bytes)


def prepare_extra(path, lower, cfg):
    if path is None:
        return None
    probes = storage.array(path)
    if len(probes) != lower.r or probes.dtype != np.float64:
        raise ValueError("Incompatible fragment RHS")
    key = storage.cache_key("resident-rhs-v1", probes.shape, stamp(path), cfg, lower.identity)
    w, done = storage.resumable_matrix(
        path.with_name("W.npy"), probes.shape, key, axis=1, order="F"
    )
    if done == probes.shape[1]:
        return None
    return probes, w, key


def solve(x, rhs_path, folder, out, policy, gpu, probes=None):
    cfg = storage.read_json(folder / "factor.json")
    rhs = storage.array(rhs_path)
    if (
        rhs.ndim != 2
        or rhs.dtype != np.float64
        or rhs.shape[0] != x.shape[1]
        or cfg["r"] != len(rhs)
    ):
        raise ValueError(
            "Projected RHS, collocation matrix and Cholesky dimensions must agree in FP64."
        )
    lower = Lower(folder, cfg)
    r, k = rhs.shape
    key = storage.cache_key("resident-rhs-v1", rhs.shape, stamp(rhs_path), cfg, lower.identity)
    y, done = storage.resumable_matrix(out, (r, k), key, axis=1, order="F")
    extra = prepare_extra(probes, lower, cfg) if done < k else None
    before = io_counts()
    clocks = dict(
        rhs_layout_s=0.0,
        rhs_stage_s=0.0,
        substitution_wall_s=0.0,
        return_and_store_s=0.0,
        flush_s=0.0,
    )
    history, layout = [], "already solved"
    caches = None
    all_engines = []
    completed_groups = 0
    if done < k:
        b = length(lower.rows[0])
        m = min(b, 1024)
        test_l = lower.block((0, 0))[:m, :m]
        test_h = np.asarray(rhs[:m, done : min(k, done + 512)])
        engines, rates = select_engines(
            gpu, policy, test_l, test_h, share_cpu=k - done >= 1024 and len(lower.rows) >= 4
        )
        all_engines = list(engines)
        del test_l, test_h
        host = policy.host_budget()
        shrink = 1.0
        source = rhs
        initial = plan_widths(lower, k - done, engines, rates, host, shrink)
        if not sum(initial) and engines[0].device is not None:
            engines, rates = [Engine()], [1.0]
            initial = plan_widths(lower, k - done, engines, rates, host, shrink)
        t = time.perf_counter()
        source, layout = column_input(Path(rhs_path), rhs, sum(initial), host, out)
        clocks["rhs_layout_s"] = time.perf_counter() - t
        while done < k:
            runtime.check_cancel()
            host = policy.host_budget() + lower.cache.used
            widths = plan_widths(lower, k - done, engines, rates, host, shrink)
            if not sum(widths):
                if engines[0].device is not None:
                    engines, rates, shrink = [Engine()], [1.0], 1.0
                    continue
                # Minimum working set for an imported large tile or a very small allocation.
                if host < 8 * (3 * b * b + r + 4 * b):
                    raise MemoryError(
                        f"One {b}-row Cholesky tile set and one RHS require more than {host / GIB:.3f} GiB."
                    )
                widths = [1]
            devices = engines[0].device is not None
            dense_cpu = (
                not devices
                and lower.dense is not None
                and r * r <= 2**31 - 1
                and (lower.dense.nbytes + 24 * r * widths[0]) < host
            )
            cpu_columns = sum(w for e, w in zip(engines, widths) if e.device is None)
            if extra is not None:
                cpu_columns += extra[0].shape[1]
            write_bytes = max(8 * r, min(256 * 2**20, host // 48))
            host_work = 8 * (6 * b * b + 6 * b * max(widths) + r * cpu_columns) + 4 * write_bytes
            # File-backed pages, the native allocator and prefetch need RAM during writeback.
            lower.cache.resize(0 if dense_cpu else max(0, int(0.83 * host) - host_work))
            if (
                not history
                or history[-1]["widths"] != widths
                or history[-1]["devices"] != [e.label for e in engines]
            ):
                history.append(
                    dict(
                        first=done,
                        widths=widths,
                        devices=[e.label for e in engines],
                        kernel="LAPACK potrs" if dense_cpu else "blocked TRSM/GEMM",
                    )
                )
            stop = done + sum(widths)
            runtime.say(
                f"Grid solve {done:,}:{stop:,}/{k:,} | "
                + ", ".join(f"{e.label} {w:,} RHS" for e, w in zip(engines, widths) if w)
                + f" | input {layout}"
            )
            if dense_cpu:
                # dpotrs accepts a Fortran-indexed factor. Avoid asking LAPACK to re-pack it per slab.
                if not lower.dense.flags.f_contiguous:
                    lower.dense = np.asfortranarray(lower.dense)
                t = time.perf_counter()
                h = np.array(source[:, done:stop], order="F", copy=True)
                clocks["rhs_stage_s"] += time.perf_counter() - t
                t = time.perf_counter()
                h, info = linalg.lapack.dpotrs(lower.dense, h, lower=1, overwrite_b=True)
                clocks["substitution_wall_s"] += time.perf_counter() - t
                if info or not np.isfinite(h).all():
                    raise ArithmeticError(f"Invalid dense grid solve (LAPACK {info}).")
                store(
                    [(engines[0], [h], slice(done, stop), None)],
                    [slice(0, r)],
                    y,
                    clocks,
                    out,
                    key,
                    write_bytes,
                )
                del h
            else:
                # Preserve factor caches across successful slabs. Space accounts for RHS and queued tiles.
                if caches is None:
                    caches = [TileCache(0) for e in engines]
                for cache, e, w in zip(caches, engines, widths):
                    cache.resize(
                        max(
                            0,
                            int(0.9 * e.space)
                            - 8 * (r * w + 6 * b * w + 6 * b * b)
                            - 2 * write_bytes,
                        )
                    )
                retry = False
                try:
                    blocked_panel(
                        lower,
                        source,
                        y,
                        done,
                        widths,
                        engines,
                        caches,
                        clocks,
                        out,
                        key,
                        write_bytes,
                        extra,
                    )
                    extra = None
                except Exception as exc:
                    if not devices or not (
                        runtime.gpu_oom_error(exc) or isinstance(exc, runtime.CPUFallbackRequired)
                    ):
                        raise
                    marker = out.with_suffix(".json")
                    if marker.is_file():
                        saved = storage.read_json(marker)
                        if saved.get("signature") == key:
                            done = max(done, int(saved["completed"]))
                    runtime.say(
                        f"GPU workspace limit at {done:,} committed columns. Replaying the uncommitted panel."
                    )
                    retry = True
                if retry:
                    caches = None
                    gc.collect()
                    if shrink <= 0.25 or max(widths) == 1:
                        engines, rates, shrink = [Engine()], [1.0], 1.0
                    else:
                        shrink *= 0.5
                    continue
            done = stop
            completed_groups += 1

    lower.cache.resize(0)
    caches = None
    runtime.say(
        f"Checking the sampled grid equation for {out.name} | triangular work "
        f"{clocks['substitution_wall_s']:.1f}s, return {clocks['return_and_store_s']:.1f}s, "
        f"flush {clocks['flush_s']:.1f}s"
    )
    ids = np.unique(np.linspace(0, r - 1, min(r, 40), dtype=int))
    cols = np.unique(np.linspace(0, k - 1, min(k, 6), dtype=int))
    target = rhs[np.ix_(ids, cols)]
    pred = cfg["shift"] * y[np.ix_(ids, cols)]
    probe = x[:, ids]
    for s in slices(r, 2048):
        pred += (probe.T @ x[:, s]) ** 2 @ y[s, :][:, cols]
    residual = float(np.linalg.norm(pred - target) / max(np.linalg.norm(target), 1e-300))
    if not np.isfinite(residual) or residual > 1e-4:
        storage.commit_matrix(out, y, key, 0)
        raise ArithmeticError(f"Sampled grid equation residual {residual:.3e}")
    if layout == "F scratch":
        # A valid result now supersedes the private layout conversion.
        scratch = out.with_name(out.stem + "_rhs_F.npy")
        scratch.unlink(missing_ok=True)
        scratch.with_suffix(".json").unlink(missing_ok=True)
    return dict(
        rank=k,
        grid_residual=residual,
        solve_backend="resident RHS",
        solve_panels=history,
        rhs_layout=layout,
        completed_groups=completed_groups,
        host_to_device_bytes=sum(e.upload_bytes for e in all_engines),
        device_to_host_bytes=sum(e.download_bytes for e in all_engines),
        logical_factor_read_bytes=lower.loaded_bytes,
        host_factor_cache_hits=lower.cache.hits,
        factor_materialization_s=lower.read_s,
        **clocks,
        **io_delta(before),
    )
