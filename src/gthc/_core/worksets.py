"""FP64 device placement, bounded tile reuse and pilots for dense contractions."""

import math
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np

from . import runtime


def slices(n, width):
    return [slice(i, min(i + width, n)) for i in range(0, n, width)]


def length(section):
    return section.stop - section.start


class TileCache:
    """Account for owned buffers in bytes. Entries can be evicted independently."""

    def __init__(self, capacity):
        self.capacity = max(0, int(capacity))
        self.used = self.hits = self.misses = 0
        self.items = OrderedDict()

    def resize(self, capacity):
        self.capacity = max(0, int(capacity))
        while self.items and self.used > self.capacity:
            _, a = self.items.popitem(last=False)
            self.used -= a.nbytes

    def get(self, key, size, read):
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key]
        self.misses += 1
        if size <= self.capacity:
            while self.items and self.used + size > self.capacity:
                _, a = self.items.popitem(last=False)
                self.used -= a.nbytes
            a = read()
            self.items[key] = a
            self.used += a.nbytes
            return a
        return read()


@contextmanager
def prefetch(keys, read):
    """One reader owns the host cache. Disk I/O overlaps the current tile."""
    keys = iter(keys)
    with ThreadPoolExecutor(max_workers=1) as pool:

        def rows():
            key = next(keys, None)
            if key is None:
                return
            future = pool.submit(read, key)
            while True:
                value = future.result()
                nxt = next(keys, None)
                if nxt is not None:
                    future = pool.submit(read, nxt)
                yield key, value
                if nxt is None:
                    return
                key = nxt

        yield rows()


class Engine:
    """JIT dispatch is asynchronous. Callers synchronize at memory and timing boundaries."""

    def __init__(self, device=None, space=0):
        self.device, self.space, self.compiled = device, int(space), {}
        self.upload_bytes = self.download_bytes = 0
        self.label = "cpu" if device is None else f"{device.device_kind} [{device.id}]"
        if device is not None:
            import jax

            self.jax = jax

    def put(self, a):
        if self.device is None:
            return np.asarray(a)
        self.upload_bytes += a.nbytes
        return self.jax.device_put(np.ascontiguousarray(a), self.device)

    def zeros(self, shape):
        if self.device is None:
            return np.zeros(shape, dtype=np.float64)
        import jax.numpy as jnp

        with self.jax.default_device(self.device):
            return jnp.zeros(shape, dtype=jnp.float64)

    def run(self, fn, *args, donate=(), static=()):
        if self.device is None:
            return fn(*args)
        key = (fn, donate, static)
        if key not in self.compiled:
            self.compiled[key] = self.jax.jit(fn, donate_argnums=donate, static_argnums=static)
        with self.jax.default_device(self.device):
            return self.compiled[key](*args)

    def ready(self, a):
        return a if self.device is None else self.jax.block_until_ready(a)

    def host(self, a):
        if self.device is None:
            return np.asarray(a)
        self.download_bytes += a.nbytes
        return np.asarray(self.jax.device_get(a))


def gpu_engines(primary, policy):
    if primary is None:
        return []

    result = []
    for index, device in enumerate(primary.jax.local_devices(backend="gpu")):
        info = runtime.GPUMemoryProbe.snapshot(index)
        try:
            stats = device.memory_stats() or {}
        except (RuntimeError, AttributeError, NotImplementedError):
            stats = {}
        cap = int(stats.get("bytes_limit") or (info or {}).get("total", 0))
        if cap <= 0:
            continue
        total = (info or {}).get("total", cap)
        live = int(stats.get("bytes_in_use") or 0)
        reserved = max(int(stats.get(k) or 0) for k in ("pool_bytes", "bytes_reserved"))
        usable = min(cap - live, policy.cfg.gpu_memory_fraction * total - live)
        if info:
            usable = min(usable, info["free"] + max(0, reserved - live))
        if usable > 0:
            result.append(Engine(device, usable))
    return result


def product(a, b):
    return a @ b


def rectangle(a, b):
    return a @ b.T


def subtract(a, lower, b):
    return a - lower @ b


def subtract_t(a, lower, b):
    return a - lower.T @ b


def forward(lower, b):
    from jax.scipy.linalg import solve_triangular

    return solve_triangular(lower, b, lower=True)


def backward(lower, b):
    from jax.scipy.linalg import solve_triangular

    return solve_triangular(lower, b, lower=True, trans="T")


def pilot(engine, a, b):
    a, b = engine.put(a), engine.put(b)
    reference = engine.host(engine.run(product, a, b))
    times = []
    for _ in range(2):
        start = time.perf_counter()
        engine.ready(engine.run(product, a, b))
        times.append(time.perf_counter() - start)
    return reference, min(times)


def select_engines(primary, policy, a, b, share_cpu=False):
    """Compare warmed FP64 GEMMs. Inputs are real panels of the current problem."""

    cpu = Engine()
    devices = gpu_engines(primary, policy)
    if not devices:
        return [cpu], [1.0]
    reference, sec = pilot(cpu, a, b)
    selected, rates = [], []
    for engine in devices:
        try:
            value, elapsed = pilot(engine, a, b)
        except Exception as exc:
            if not runtime.gpu_oom_error(exc):
                raise
            continue
        rel = np.linalg.norm(value - reference) / max(np.linalg.norm(reference), 1e-300)
        runtime.say(
            f"FP64 pilot {engine.label}: {1e3 * elapsed:.2f} ms, CPU {1e3 * sec:.2f} ms, relative difference {rel:.2e}"
        )
        if np.isfinite(rel) and rel < 1e-10:
            selected.append(engine)
            rates.append(1 / max(elapsed, 1e-9))
    cpu_rate = 1 / max(sec, 1e-9)
    if share_cpu and selected and 0.08 * sum(rates) <= cpu_rate <= 8 * sum(rates):
        # Enqueue the GPU work first. The CPU BLAS team then handles its own columns.
        return selected + [cpu], rates + [cpu_rate]
    if not selected or sum(rates) < cpu_rate:
        return [cpu], [1.0]
    return selected, rates


def distribute(count, caps, rates):
    """Integer water filling, bounded by per-device capacity and the remaining columns."""
    widths = [0] * len(caps)
    left = min(int(count), sum(caps))
    while left:
        active = [i for i, cap in enumerate(caps) if widths[i] < cap]
        weight = sum(rates[i] for i in active)
        proposals = [
            min(caps[i] - widths[i], max(1, int(left * rates[i] / weight))) for i in active
        ]
        for i, proposal in zip(active, proposals):
            take = min(left, proposal)
            widths[i] += take
            left -= take
    return widths


def balanced_width(n, cap, multiple=64):
    """Distribute a short tail across passes, retaining BLAS-friendly inner widths."""
    cap = max(1, min(int(cap), n))
    width = math.ceil(n / math.ceil(n / cap))
    return min(cap, math.ceil(width / multiple) * multiple)


def io_counts():
    import psutil

    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        minor, major = ru.ru_minflt, ru.ru_majflt
    except ImportError:
        minor = major = None
    try:
        v = psutil.Process().io_counters()
        rb, wb = v.read_bytes, v.write_bytes
    except (AttributeError, OSError, psutil.Error):
        rb = wb = None
    return dict(os_read_bytes=rb, os_write_bytes=wb, minor_faults=minor, major_faults=major)


def io_delta(before):
    after = io_counts()
    return {
        k: v - before[k] if v is not None and before[k] is not None else None
        for k, v in after.items()
    }
