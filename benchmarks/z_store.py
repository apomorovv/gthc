"""Precompute the upper block triangle of Z = Y Y.T as sequential FP64 tiles."""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from gthc._core import runtime, storage
from gthc._core.storage import array
from gthc._core.storage import atomic_json as save
from gthc._core.storage import read_json as load
from gthc._core.worksets import TileCache, io_counts, io_delta, length, rectangle, slices


class PackedZ:
    def __init__(self, r, width, data=None):
        self.r, self.width, self.data = int(r), int(width), data
        self.rows = slices(r, width)
        self.prefix = None
        self.tail = None
        self.offsets = [0]
        for s in self.rows:
            self.offsets.append(self.offsets[-1] + length(s) * (r - s.start))
        self.words = self.offsets[-1]

    def block(self, i, j):
        if j < i:
            return self.block(j, i).T
        s, t = self.rows[i], self.rows[j]
        offset = self.offsets[i] + length(s) * (t.start - s.start)
        count = length(s) * length(t)
        if self.tail is not None and offset >= self.data.size:
            offset -= self.data.size
            return self.tail[offset : offset + count].reshape(length(s), length(t))
        data = (
            self.prefix
            if self.prefix is not None and offset + count <= self.prefix.size
            else self.data
        )
        return data[offset : offset + count].reshape(length(s), length(t))

    def read(self, s, t):
        """Fast path for native tiles; permit narrower tiles after a change of machine/backend."""
        i, j = s.start // self.width, t.start // self.width
        if s.stop <= self.rows[i].stop and t.stop <= self.rows[j].stop:
            return self.block(i, j)[
                s.start - self.rows[i].start : s.stop - self.rows[i].start,
                t.start - self.rows[j].start : t.stop - self.rows[j].start,
            ]
        result = np.empty((length(s), length(t)))
        for ii in range(i, (s.stop - 1) // self.width + 1):
            si = self.rows[ii]
            lo, hi = max(s.start, si.start), min(s.stop, si.stop)
            for jj in range(j, (t.stop - 1) // self.width + 1):
                sj = self.rows[jj]
                a, b = max(t.start, sj.start), min(t.stop, sj.stop)
                result[lo - s.start : hi - s.start, a - t.start : b - t.start] = self.block(ii, jj)[
                    lo - si.start : hi - si.start, a - sj.start : b - sj.start
                ]
        return result


def identity(yfile):
    st = yfile.stat()
    return [st.st_size, st.st_mtime_ns]


def open_z(bench, yfile):
    meta = load(bench / "z_layout.json")
    if meta["source"] != identity(yfile):
        raise ValueError("Z belongs to a different corrected Y.")
    path = bench / "explicit_z.npy"
    data = array(path)
    z = PackedZ(meta["rank"], meta["block"], data)
    marker = load(path.with_suffix(".json"))
    if (
        data.dtype != np.float64
        or data.shape != (z.words,)
        or marker != dict(signature=meta["key"], completed=z.words)
    ):
        raise ValueError("Incomplete or incompatible explicit Z checkpoint.")
    return z


def disk_words(z, ram_tail_bytes):
    # The packed file ends on a whole block-row boundary. Keep the last rows
    # in RAM, after Y's active working set has become smaller.
    goal = max(1, z.words - max(0, int(ram_tail_bytes)) // 8)
    return next(i for i in z.offsets if i >= goal)


def form(folder, bench, policy, engines, width, in_memory=False, ram_tail_bytes=None):
    before = io_counts()
    path = bench / "explicit_z.npy"
    yfile = folder / "fit/Y_corrected.npy"
    y = array(yfile)
    r, k = y.shape
    meta_file = bench / "z_layout.json"
    source = identity(yfile)
    previous_words = None
    if not in_memory and meta_file.is_file():
        old = load(meta_file)
        if old.get("source") == source and old.get("rank") == r:
            width = old["block"]
            if path.is_file():
                previous_words = old.get("disk_words", PackedZ(r, width).words)
    z = PackedZ(r, width)
    token = storage.cache_key("upper-blocks-fp64-v1", source, r, k, width)
    if in_memory:
        on_disk = 0
        dest, first = np.empty(z.words, dtype=np.float64), 0
    else:
        on_disk = disk_words(z, ram_tail_bytes or 0)
        if previous_words in z.offsets and previous_words >= on_disk:
            on_disk = previous_words
        if on_disk < z.words:
            token = storage.cache_key("upper-blocks-split-v1", token, on_disk)
            z.tail = np.empty(z.words - on_disk, dtype=np.float64)
        dest, first = storage.resumable_matrix(path, (on_disk,), token, axis=0, order="C")
        if first not in z.offsets:
            raise ValueError("Z checkpoint is not on a complete block-row boundary.")
        save(meta_file, dict(source=source, rank=r, block=width, key=token, disk_words=on_disk))
    z.data = dest
    groups = min(len(engines), len(z.rows))
    engines = engines[:groups]
    host = policy.host_budget() - 8 * (z.words - on_disk)
    caches = [
        TileCache(
            max(0, int(0.94 * e.space) - 8 * (5 * width * width + 4 * width * k))
            if e.device is not None
            else 0
        )
        for e in engines
    ]
    if y.nbytes + 8 * groups * (4 * width * k + 4 * width * width) < host:
        y = np.array(y, order="C", copy=True)

    def write_row(i, engine, cache):
        z.rows[i]

        def panel(j):
            t = z.rows[j]
            if engine.device is None:
                return np.asarray(y[t])
            return cache.get(j, 8 * length(t) * k, lambda: engine.put(y[t]))

        left = panel(i)
        previous = None
        order = range(i, len(z.rows))
        if engine.device is not None and (i // groups) % 2:
            order = reversed(order)
        for j in order:
            runtime.check_cancel()
            current = engine.run(rectangle, left, panel(j))
            if previous is not None:
                jj, rect = previous
                z.block(i, jj)[:] = engine.host(rect)
            previous = j, current
        j, value = previous
        z.block(i, j)[:] = engine.host(value)

    start = bisect_right(z.offsets, first) - 1
    tier = "RAM" if in_memory else ("RAM + disk" if z.tail is not None else "disk")
    runtime.say(
        f"Form explicit Z from corrected Y | {(z.words - on_disk) * 8 / 2**30:.2f} GiB RAM, "
        f"{on_disk * 8 / 2**30:.2f} GiB disk | block {width:,} | "
        + ", ".join(e.label for e in engines)
    )
    with ThreadPoolExecutor(max_workers=groups) as pool:
        for i in range(start, len(z.rows), groups):
            stop = min(i + groups, len(z.rows))
            tasks = [
                pool.submit(write_row, j, engines[j - i], caches[j - i]) for j in range(i, stop)
            ]
            for task in tasks:
                task.result()
            if z.offsets[i] < on_disk:
                storage.commit_matrix(path, dest, token, min(on_disk, z.offsets[stop]))
            runtime.progress_update(
                "pack_z", f"Explicit Z block rows {stop}/{len(z.rows)}", force=stop == len(z.rows)
            )
    result = dict(
        tier=tier,
        bytes=z.words * 8,
        disk_bytes=on_disk * 8,
        ram_bytes=(z.words - on_disk) * 8,
        already_formed=first == z.words,
        first_block_row=start,
        full_square_bytes=8 * r * r,
        backend=[e.label for e in engines],
        storage="packed upper block triangle",
        block=width,
        **io_delta(before),
    )
    return (z, result) if in_memory or ram_tail_bytes is not None else result
