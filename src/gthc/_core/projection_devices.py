"""Split independent spatial rows across GPUs; prepare each quadrature tile once."""

import math

import numpy as np

from . import runtime, tiles
from .worksets import gpu_engines, slices


class ProjectionDevice:
    """Expose the existing projection kernels on one explicitly placed JAX device."""

    def __init__(self, engine):
        import jax.numpy as jnp

        self.engine, self.xp = engine, jnp
        self.packet_ids = set()
        self.packet_cache = {}
        self.remaining = 0
        self.reused = 0

    def cache_packets(self, packets, budget):
        # These host arrays remain alive until the complete window is consumed.
        # Restrict reuse to immutable tile inputs. Raw sums are donated to JAX.
        self.remaining = int(budget)
        self.packet_cache.clear()
        self.packet_ids = (
            {
                id(a)
                for _, phi, data in packets
                for a in (phi, *data[:3])
                if isinstance(a, np.ndarray)
            }
            if budget > 0
            else set()
        )

    def bucket(self, n, block):
        return max(block, math.ceil(n / block) * block)

    def padded_array(self, a, shape):
        key = (id(a), shape)
        if key in self.packet_cache:
            self.reused += self.packet_cache[key].nbytes
            return self.packet_cache[key]
        h = a
        if a.shape != shape:
            h = np.zeros(shape, dtype=np.float64)
            h[tuple(slice(0, n) for n in a.shape)] = a
        value = self.engine.put(h)
        if id(a) in self.packet_ids and value.nbytes <= self.remaining:
            self.remaining -= value.nbytes
            self.packet_cache[key] = value
        return value

    def integer(self, a):
        import jax

        return jax.device_put(np.asarray(a, dtype=np.int32), self.engine.device)

    def ready(self, a):
        return self.engine.ready(a)

    def host(self, a):
        return self.engine.host(a)

    def call(self, label, fn, *args, static=(), donate=()):
        return self.engine.run(fn, *args, static=static, donate=donate)


class ShardedAccumulator:
    def __init__(self, X, products, plan, primary, saved=None):

        engines = gpu_engines(primary, runtime.RESOURCE_POLICY)
        if len(engines) < plan.shards:
            raise runtime.CPUFallbackRequired("Visible devices changed since the projection pilot.")
        r = X.shape[1]
        self.blocks, self.checked = [], False
        for e, s in zip(engines, slices(r, math.ceil(r / plan.shards))):
            d = ProjectionDevice(e)
            with e.jax.default_device(e.device):
                acc = tiles.Accumulator(
                    X[:, s], products, plan, d, None if saved is None else saved[s]
                )
            self.blocks.append((s, d, acc))

    def update(self, ids, phi, data):
        if phi is None:
            return
        for _, d, acc in self.blocks:
            with d.engine.jax.default_device(d.engine.device):
                acc.update(ids, phi, data)
        for _, d, acc in self.blocks:
            d.ready(acc.raw)
        self.checked = all(acc.checked for _, _, acc in self.blocks)

    def rows(self, start, stop):
        values = [
            acc.rows(max(start, s.start) - s.start, min(stop, s.stop) - s.start)
            for s, _, acc in self.blocks
            if s.start < stop and start < s.stop
        ]
        return values[0] if len(values) == 1 else np.concatenate(values, axis=0)
