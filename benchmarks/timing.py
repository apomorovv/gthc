"""Matched, density-dependent Coulomb and exchange using factorized or precomputed interactions."""

import gc
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from gthc._core import runtime, storage
from gthc._core.storage import array
from gthc._core.storage import atomic_json as save
from gthc._core.storage import read_json as load
from gthc._core.worksets import (
    Engine,
    TileCache,
    gpu_engines,
    length,
    product,
    select_engines,
    slices,
)

from . import z_store
from .monitor import Sampler


def add_mv(acc, a, v):
    return acc + a @ v


def add_tmv(acc, a, v):
    return acc + a.T @ v


def density(u):
    return 2 * (u * u).sum(axis=1)


def add_j(acc, xt, v):
    return acc + xt.T @ (v[:, None] * xt)


def add_k_mid(acc, z, ui, uj, xt, weight):
    return acc + ((z * (ui @ uj.T)) @ xt) * weight


def add_factor_k(mid, yi, yj, ui, uj, xt, weight):
    # XLA may fuse the tile product with the exchange epilogue.
    return add_k_mid(mid, yi @ yj.T, ui, uj, xt, weight)


def add_k_row(acc, xt, mid):
    return acc + xt.T @ mid


def sym_half(a):
    return a + a.T


def signed_j(j, m, c, mc, sign):
    return j + (2 * sign * (c * mc).sum()) * m


def signed_k(k, mc, sign):
    return k + (2 * sign) * (mc @ mc.T)


def data_budget(n, r, k, p, b, channels):
    # Two outputs, symmetrization/BLAS work, repaired AO block, retained U, and queued factor panels.
    return 8 * (
        (5 + min(channels, 1)) * n * n
        + r * (p + 3)
        + 4 * n * p
        + 6 * b * b
        + b * (4 * n + 3 * k + 4 * p)
    )


def tile_cap(n, r, k, p, channels, space):
    lo, hi = 0, min(r, math.isqrt(2**31 - 1), (2**31 - 1) // max(n, k, 1))
    while lo < hi:
        b = (lo + hi + 1) // 2
        if data_budget(n, r, k, p, b, channels) <= space:
            lo = b
        else:
            hi = b - 1
    return lo


def resolve_devices(plan, gpu, policy):
    if gpu is None or plan["backend"] == "cpu":
        return [Engine()]
    by_id = {e.device.id: e for e in gpu_engines(gpu, policy)}
    if not all(i in by_id for i in plan["device_ids"]):
        raise runtime.CPUFallbackRequired("The GPU set selected for the matched benchmark changed.")
    return [by_id[i] for i in plan["device_ids"]]


def trial_width(engine, y, x, occ, b):
    # Use actual site rows. Limit contracted pilot dimensions so tuning is inexpensive.
    k = min(y.shape[1], 2048)
    n = min(x.shape[0], 1024)
    p = min(occ.shape[1], 128)
    yi = engine.put(y[:b, :k])
    xt = engine.put(np.ascontiguousarray(x[:n, :b].T))
    u = engine.put(np.ascontiguousarray(x[:n, :b].T @ occ[:n, :p]))
    mid = engine.zeros((b, n))

    def pair(a, xt, u, mid):
        z = a @ a.T
        return add_k_mid(mid, z, u, u, xt, 2.0)

    engine.ready(engine.run(pair, yi, xt, u, mid))
    times = []
    for _ in range(3):
        start = time.perf_counter()
        engine.ready(engine.run(pair, yi, xt, u, mid))
        times.append(time.perf_counter() - start)
    return b * b / max(float(np.median(times)), 1e-12)


def get_plan(case, bench, cfg, policy, gpu, occ):
    x = array(case / "x/X.npy")
    y = array(case / "fit/Y_corrected.npy")
    n, r = x.shape
    k, p = y.shape[1], occ.shape[1]
    # A CPU replay must never restore a GPU-only plan. A new protocol also binds the hardware.
    mode = "cpu" if gpu is None else "auto"
    dest = bench / f"jk_plan_{mode}.json"
    host = policy.host_budget()
    cached = load(dest) if dest.is_file() else None
    if cached:
        engines = resolve_devices(cached, gpu, policy)
        space = min([host] + [e.space for e in engines if e.device is not None])
        if data_budget(n, r, k, p, cached["block"], cfg["atomic_channels"]) <= space:
            save(bench / "jk_plan.json", cached)
            return cached
    m = min(r, 1024)
    q = min(k, 2048)
    engines, rates = select_engines(gpu, policy, y[:m, :q], y[:m, :q].T)
    space = min([host] + [e.space for e in engines if e.device is not None])
    cap = tile_cap(n, r, k, p, cfg["atomic_channels"], space)
    if not cap and engines[0].device is not None:
        engines, rates, space = [Engine()], [1.0], host
        cap = tile_cap(n, r, k, p, cfg["atomic_channels"], space)
    if cap < 1:
        raise MemoryError(
            f"J/K requires working space for the AO outputs and occupied projections ({data_budget(n, r, k, p, 1, cfg['atomic_channels']) / 2**30:.2f} GiB estimated)."
        )
    # Tile sizes are pilot candidates; no production AO-count or residency cutoff.
    top = min(cap, max(512, 2 ** int(math.log2(max(1, math.sqrt(r * max(n, k, p) / 64))))), 16384)
    choices = sorted({min(cap, top), min(cap, max(128, top // 2)), min(cap, max(64, top // 4))})
    scores = {}
    for b in choices:
        try:
            scores[b] = trial_width(engines[0], y, x, occ, b)
        except Exception as exc:
            if not runtime.gpu_oom_error(exc):
                raise
    if not scores:
        if gpu is not None:
            raise runtime.CPUFallbackRequired("No J/K GPU tile passed the working-set pilot.")
        raise MemoryError("No J/K CPU tile passed the working-set pilot.")
    peak = max(scores.values())
    width = max(b for b in scores if scores[b] >= 0.9 * peak)
    plan = dict(
        block=int(width),
        backend="cpu" if engines[0].device is None else "gpu",
        devices=[e.label for e in engines],
        device_ids=[e.device.id for e in engines if e.device is not None],
        rates=rates,
        tile_pilot_site_pairs_per_s=scores,
    )
    save(dest, plan)
    save(bench / "jk_plan.json", plan)
    return plan


def row_owners(parts, rates):
    loads = [0.0] * len(rates)
    owners = [[] for _ in rates]
    for i, s in enumerate(parts):
        dev = min(range(len(rates)), key=lambda j: loads[j] / rates[j])
        owners[dev].append(i)
        loads[dev] += length(s) * (parts[-1].stop - s.start)
    return owners


class Arm:
    def __init__(self, e, owners, x, f, kind, b, p, channels):
        self.e, self.owners, self.x, self.f, self.kind = e, owners, x, f, kind
        self.n, self.r = x.shape
        self.rows = slices(self.r, b)
        k = f.shape[1] if kind == "y" else b
        room = max(0, int(0.94 * e.space) - data_budget(self.n, self.r, k, p, b, len(channels[0])))
        self.xcache = TileCache(min(x.nbytes, room))
        room -= self.xcache.capacity
        matrix_bytes = sum(m.nbytes for group in channels for m in group)
        self.channel_cache = TileCache(min(matrix_bytes, room))
        self.cache = TileCache(max(0, room - self.channel_cache.capacity))

    def xt(self, i):
        s = self.rows[i]
        if self.e.device is None:
            return self.x[:, s].T
        return self.xcache.get(i, 8 * self.n * length(s), lambda: self.e.put(self.x[:, s].T))

    def yf(self, i):
        s = self.rows[i]
        if self.e.device is None:
            return self.f[s]
        return self.cache.get(i, 8 * length(s) * self.f.shape[1], lambda: self.e.put(self.f[s]))

    def ztile(self, i, j):
        s, t = self.rows[i], self.rows[j]
        if self.e.device is None:
            return self.f.read(s, t)
        return self.cache.get(
            (i, j), 8 * length(s) * length(t), lambda: self.e.put(self.f.read(s, t))
        )

    def compute(self, c, channels, with_j, with_k, correction):
        e = self.e
        if not self.owners:
            return None, None
        c = e.put(c)
        u, rho = [], []
        for i in range(len(self.rows)):
            ui = e.run(product, self.xt(i), c)
            if with_k:
                u.append(ui)
            if with_j:
                rho.append(e.run(density, ui))
            if i % 2 == 1:
                e.ready(rho[-1] if with_j else u[-1])
        jmat = e.zeros((self.n, self.n)) if with_j else None
        half = e.zeros((self.n, self.n)) if with_k else None
        y_arm = self.kind == "y"
        v = None
        if with_j and y_arm:
            gamma = e.zeros((self.f.shape[1],))
            for j, rj in enumerate(rho):
                gamma = e.run(add_tmv, gamma, self.yf(j), rj, donate=(0,))
                if j % 2 == 1:
                    e.ready(gamma)
            for i in self.owners:
                vi = e.run(product, self.yf(i), gamma)
                jmat = e.run(add_j, jmat, self.xt(i), vi, donate=(0,))
                if i % 2 == 1:
                    e.ready(jmat)
        elif with_j:
            v = [e.zeros((length(s),)) for s in self.rows]
        if with_k or (with_j and not y_arm):
            for row_number, i in enumerate(self.owners):
                runtime.check_cancel()
                mid = e.zeros((length(self.rows[i]), self.n)) if with_k else None
                left = self.yf(i) if y_arm else None
                order = range(i, len(self.rows))
                if y_arm and e.device is not None and row_number % 2:
                    order = reversed(order)
                for step, j in enumerate(order):
                    if y_arm:
                        mid = e.run(
                            add_factor_k,
                            mid,
                            left,
                            self.yf(j),
                            u[i],
                            u[j],
                            self.xt(j),
                            1.0 if i == j else 2.0,
                            donate=(0,),
                        )
                    else:
                        z = self.ztile(i, j)
                    if v is not None:
                        v[i] = e.run(add_mv, v[i], z, rho[j], donate=(0,))
                        if i != j:
                            v[j] = e.run(add_tmv, v[j], z, rho[i], donate=(0,))
                    if with_k and not y_arm:
                        mid = e.run(
                            add_k_mid,
                            mid,
                            z,
                            u[i],
                            u[j],
                            self.xt(j),
                            1.0 if i == j else 2.0,
                            donate=(0,),
                        )
                    if step % 2 == 1:
                        e.ready(mid if with_k else v[i])
                if with_k:
                    half = e.run(add_k_row, half, self.xt(i), mid, donate=(0,))
                    e.ready(half)
                runtime.progress_update(
                    "jk_" + e.label,
                    f"{self.kind.upper()} {e.label}: site block {row_number + 1}/{len(self.owners)}",
                )
        if v is not None:
            for i, vi in enumerate(v):
                jmat = e.run(add_j, jmat, self.xt(i), vi, donate=(0,))
                if i % 2 == 1:
                    e.ready(jmat)
        kmat = e.run(sym_half, half, donate=(0,)) if with_k else None
        if correction:
            for side, group in enumerate(channels):
                sign = -1.0 if side == 0 else 1.0
                for idx, m in enumerate(group):
                    dm = (
                        self.channel_cache.get((side, idx), m.nbytes, lambda: e.put(m))
                        if e.device is not None
                        else m
                    )
                    mc = e.run(product, dm, c)
                    if with_j:
                        jmat = e.run(signed_j, jmat, dm, c, mc, sign, donate=(0,))
                    if with_k:
                        kmat = e.run(signed_k, kmat, mc, sign, donate=(0,))
        return (e.host(jmat) if with_j else None, e.host(kmat) if with_k else None)


def reduce_results(rows):
    outputs = []
    for pieces in zip(*rows):
        values = [p for p in pieces if p is not None]
        if len(values) <= 1:
            outputs.append(values[0] if values else None)
        else:
            a = np.array(values[0], copy=True)
            for value in values[1:]:
                a += value
            outputs.append(a)
    return tuple(outputs)


def prepare_explicit(case, bench, cfg, policy, gpu, b, n, p):
    """Finish formation before timing a density build. Persist its measured phase separately."""
    import errno

    yfile = case / "fit/Y_corrected.npy"
    y = array(yfile)
    r, k = y.shape
    path = bench / "form_z.json"
    old = load(path) if path.is_file() else {}
    try:
        z = z_store.open_z(bench, yfile)
    except (OSError, KeyError, ValueError, EOFError):
        z = None
    if z is not None and old.get("status") == "done":
        return z
    stored = z_store.PackedZ(r, b).words * 8
    # The RAM path avoids an entire packed-file write and read on roomy machines.
    # Reserve the live input/output and BLAS workspaces; a partial disk build always resumes.
    in_memory = (
        not cfg.get("keep_z", False)
        and not (bench / "explicit_z.npy").exists()
        and stored + y.nbytes + data_budget(n, r, k, p, b, cfg["atomic_channels"])
        < policy.host_budget()
    )
    # If the packed file cannot be created but RAM fits the triangle and streaming workspace,
    # keep Y mapped and build Z directly in RAM.
    if not in_memory and not cfg.get("keep_z", False) and not (bench / "explicit_z.npy").exists():
        import shutil

        in_memory = stored + 4096 > shutil.disk_usage(bench).free and (
            stored + data_budget(n, r, k, p, b, cfg["atomic_channels"]) < policy.host_budget()
        )
    source = z_store.identity(yfile)
    previous = (
        old.get("seconds", 0.0)
        if old.get("source") == source
        and old.get("tier") in ("disk", "RAM + disk")
        and old.get("status") != "done"
        else 0.0
    )
    rec = dict(
        stage="form_z",
        status="running",
        threads=cfg.get("threads"),
        hardware=cfg.get("hardware", {}),
        implementation=Path(__file__).resolve().parent.name,
        tier="RAM" if in_memory else "disk",
        source=source,
        seconds=previous,
        prior_attempt=bool(previous),
    )
    save(path, rec)
    start = time.perf_counter()
    with Sampler() as mem:
        try:
            m, q = min(1024, r), min(2048, k)
            engines, _ = select_engines(gpu, policy, y[:m, :q], y[:m, :q].T)
            if in_memory:
                try:
                    z, details = z_store.form(case, bench, policy, engines, b, in_memory=True)
                except MemoryError:
                    in_memory = False
                    gc.collect()
                    runtime.say(
                        "Host allocation changed. Continuing with a disk-backed explicit Z."
                    )
            if not in_memory:
                rec["tier"] = "disk"
                # Use the trailing complete block rows as RAM-resident storage.
                # The durable prefix resumes from its last committed row. KEEP_Z
                # requests a complete reusable file, so it disables this split.
                tail_budget = 0
                if not cfg.get("keep_z", False):
                    teams = len(engines)
                    work = max(
                        teams * data_budget(n, r, b, p, b, cfg["atomic_channels"]),
                        8 * teams * (4 * b * k + 4 * b * b),
                    )
                    tail_budget = max(0, int(0.90 * policy.host_budget()) - 8 * n * r - work)
                z, details = z_store.form(
                    case, bench, policy, engines, b, ram_tail_bytes=tail_budget
                )
            rec.update(status="done", values=details, tier=details["tier"])
        except BaseException as exc:
            rec.update(
                status=(
                    "interrupted"
                    if isinstance(exc, KeyboardInterrupt)
                    else "capacity"
                    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC
                    else "error"
                ),
                reason=str(exc),
            )
            raise
        finally:
            rec["seconds"] = previous + time.perf_counter() - start
            mem.tick()
            rec.update(mem.fields())
            save(path, rec)
    runtime.say(f"Explicit Z formation: {rec['seconds']:.3f} s ({rec['tier']})")
    return z


def apply_arm(case, opt, policy, gpu, kind, bench):
    from gthc._core.atomic_model import load_channels

    c = array(bench / "occ.npy")
    beta = array(bench / "beta.npy") if (bench / "beta.npy").is_file() else None
    if (bench / "jk_cpu.json").is_file():
        gpu = None
    plan = get_plan(case, bench, opt, policy, gpu, c)
    engines = resolve_devices(plan, gpu, policy)
    x = array(case / "x/X.npy")
    yfile = case / "fit/Y_corrected.npy"
    factor = (
        array(yfile)
        if kind == "y"
        else prepare_explicit(case, bench, opt, policy, gpu, plan["block"], x.shape[0], c.shape[1])
    )
    channels = load_channels(case)
    n, r = x.shape
    b = plan["block"]
    owners = row_owners(slices(r, b), plan["rates"])
    # Keep large immutable inputs in RAM if the actual allocation allows. Otherwise the
    # OS can reclaim their mapped pages, including packed Z pages streamed by the GPU.
    host_room = max(
        0,
        policy.host_budget()
        - len(engines)
        * data_budget(
            n, r, array(yfile).shape[1] if kind == "y" else b, c.shape[1], b, len(channels[0])
        ),
    )
    stages = {}

    def host_input(a, name):
        nonlocal host_room
        if not isinstance(a, np.memmap):
            stages[name] = "RAM"
            return a
        if a.nbytes <= host_room:
            host_room -= a.nbytes
            stages[name] = "RAM"
            return np.array(a, copy=True, order="K")
        stages[name] = "mmap"
        return a

    x = host_input(x, "X")
    if kind == "y":
        factor = host_input(factor, "Y")
    else:
        factor.data = host_input(factor.data, "Z")
        if factor.tail is not None:
            stages["Z"] += f" + {factor.tail.nbytes / 2**30:.2f} GiB RAM tail"
        elif stages["Z"] == "mmap":
            # Repeated streaming of a triangle larger than RAM can evict the
            # start of every pass. Pin a prefix of complete block rows in RAM.
            words = max(offset for offset in factor.offsets if 8 * offset <= 0.8 * host_room)
            if words:
                factor.prefix = np.array(factor.data[:words], copy=True)
                stages["Z"] = f"mmap + {words * 8 / 2**30:.2f} GiB retained in RAM"
                runtime.say(stages["Z"])
    arms = [
        Arm(e, rows, x, factor, kind, b, c.shape[1], channels) for e, rows in zip(engines, owners)
    ]
    repeats = opt["repeats"]
    with ThreadPoolExecutor(max_workers=len(arms)) as pool:

        def spin(occ, wj, wk):
            if len(arms) == 1:
                return arms[0].compute(occ, channels, wj, wk, True)
            jobs = [
                pool.submit(a.compute, occ, channels, wj, wk, i == 0) for i, a in enumerate(arms)
            ]
            return reduce_results([job.result() for job in jobs])

        def build(wj=True, wk=True):
            j, k = spin(c, wj, wk)
            if beta is not None:
                jb, kb = spin(beta, wj, wk)
                return (
                    0.5 * (j + jb) if wj else None,
                    np.stack((k * 0.5, kb * 0.5)) if wk else None,
                )
            return j, k

        def timed(wj, wk):
            t = time.perf_counter()
            j, k = build(wj, wk)
            return time.perf_counter() - t, j, k

        with Sampler() as full:
            warmup, j, k = timed(True, True)
            del j, k
            times = []
            with Sampler() as warm:
                for rep in range(repeats):
                    seconds, j, k = timed(True, True)
                    times.append(seconds)
                    runtime.say(f"{kind.upper()} J+K {rep + 1}/{repeats}: {seconds:.3f} s")
                    if rep + 1 < repeats:
                        del j, k
            storage.atomic_npy(bench / f"J_{kind}.npy", j)
            storage.atomic_npy(bench / f"K_{kind}.npy", k)
            del j, k
            # Joint warm-up exercised each of these kernels, including both correction terms.
            js, j_only, _ = timed(True, False)
            del j_only
            ks, _, k_only = timed(False, True)
            del k_only
            runtime.say(f"{kind.upper()} standalone J {js:.3f} s, K {ks:.3f} s")
    return dict(
        warm_seconds=times,
        median_s=float(np.median(times)),
        warmup_s=warmup,
        standalone_J_s=js,
        standalone_K_s=ks,
        component_repeats=1,
        host_inputs=stages,
        device_cache_bytes=[
            dict(X=a.xcache.used, factor=a.cache.used, channels=a.channel_cache.used) for a in arms
        ],
        warm_memory=warm.fields(),
        application_memory=full.fields(),
        **plan,
    )
