"""Project a physical product panel over all sites using a bounded queue of quadrature tiles."""

import gc
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import numpy as np

from . import runtime, storage
from . import tiles as tile_ops
from .projection_devices import ProjectionDevice
from .worksets import gpu_engines, slices


def host_shape(n, r, products, q, b, host, workers):
    """Size two packet windows, the running sums, CPU producer and staging buffers."""
    # A packet holds screened phi and either dense V or a checked interpolation.
    # The latter may additionally carry a q by min(q,384) interpolation.
    fixed = 8 * (3 * q * n + 3 * b * n + workers * 64 * q)
    x_pages = min(8 * n * r, host // 5)
    for groups in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128):
        c = math.ceil(products / groups)
        packet = 8 * (q * (n + c + min(q, 384)) + 2 * c + n)
        scratch = 8 * (q * 11 * c + 2 * 384 * c + 4 * b * (c + q))
        remaining = host - (fixed + x_pages + 8 * r * c + scratch)
        # Leave space for simultaneous, bounded device staging and dirty file pages.
        staging = min(host // 7, 8 * r * (n + c))
        window = (remaining - staging) // (2 * packet)
        if window >= 8 or (window >= 1 and r <= 4 * b):
            return c, max(1, min(192, int(window))), staging
        if c == 1:
            break
    return None


def fits(x, products, policy):
    n, r = x.shape
    return (
        host_shape(n, r, products, 1024, min(1536, r), policy.host_budget(), runtime.CPU_THREADS)
        is not None
    )


def device_ranges(devices, n, r, p, q, b, staging):
    """Divide one panel over available GPUs and bound the size of each transfer."""
    result = []
    for eng in devices:
        extra = 8 * (6 * q * (n + p + b) + 6 * b * (n + p + q))
        words = max(0, eng.space - extra) // 8
        # Avoid one large BFC allocation or 32-bit element offsets in individual buffers.
        rows = min(
            words // (n + p),
            (2**31 - 1) // max(n, p),
            staging // (8 * max(1, len(devices)) * max(n, p)),
        )
        rows = (rows // b) * b
        if rows >= b:
            result.append((eng, rows))
    if not result:
        return []
    # Use equal-sized rounds where possible, without making the last GPU idle.
    total = sum(v for _, v in result)
    rounds = math.ceil(r / total)
    remaining = r
    jobs = []
    for eng, cap in result:
        if remaining <= 0:
            break
        share = min(remaining, max(b, math.ceil(r * cap / (total * b)) * b))
        start = r - remaining
        width = min(cap, math.ceil(share / (rounds * b)) * b)
        jobs.append((eng, [slice(start + i.start, start + i.stop) for i in slices(share, width)]))
        remaining -= share
    return jobs


def all_resident(jobs, n, p, q, b, staging):
    # A device with ample VRAM may hold multiple individual arrays, each
    # under the index limit. Keep them all through the quadrature sweep.
    for engine, bands in jobs:
        if len(bands) == 1:
            continue
        padded = sum(math.ceil((s.stop - s.start) / b) * b for s in bands)
        needed = 8 * (padded * (n + p) + 6 * q * (n + p + b) + 6 * b * (n + p + q))
        if needed > min(int(0.90 * engine.space), 6 * staging // len(jobs)):
            return False
    return True


def choose(mol, x, basis, points, weights, cfg, policy, gpu, folder, key, x_max):
    """Compare measured prepare and contraction times per full sweep of all requested products."""
    n, r = x.shape
    p = len(basis.pairs)
    host = policy.host_budget()
    devices = gpu_engines(gpu, policy)
    trials = []
    team = runtime.CPU_THREADS
    large = r > 4096 and p >= 768
    # Each entry changes a real work dimension. Avoid compiling a cartesian product of shapes.
    tests = [("cpu", 1024, 1536, False)]
    if large:
        tests.append(("cpu", 1024, 1536, True))
    if team >= 2:
        tests.append(("pipeline", 1024, 1536, False))
    if team >= 2 and large:
        tests.append(("pipeline", 1024, 1536, True))
    if large and not devices:
        tests.append(("cpu", 2048, 3072, False))
    if devices:
        tests.append(("gpu", 1024, 1536, False))
        if large:
            tests.extend([("gpu", 1024, 1536, True), ("gpu", 2048, 3072, True)])
    for device, q, rows, compress in tests:
        threaded = device == "pipeline"
        if threaded:
            device = "cpu"
        q, b = min(q, len(points)), min(rows, r)
        shape = host_shape(n, r, p, q, b, host, team)
        if shape is None:
            continue
        c, window, staging = shape
        if device == "gpu":
            jobs = device_ranges(devices, n, r, c, q, b, staging)
            if not jobs:
                continue
            count = len(jobs)
            if all_resident(jobs, n, c, q, b, staging):
                window = 1
        else:
            count, window = 1, 1
        ahead = int(team > 1 and (device == "gpu" or threaded))
        workers = max(1, team // 2) if threaded else team - ahead
        plan = tile_ops.TilePlan(
            device,
            q,
            b,
            c,
            ahead,
            workers,
            host,
            0,
            compress,
            shards=count,
            window=window,
            staging=staging,
        )
        sample = min(r, 2 * b)
        trial = replace(plan, shards=1, window=0)
        d = gpu if device == "gpu" else None
        try:
            # A small sample bounds trial memory, even for a hundred-GIB projection.
            start = time.perf_counter()
            # Time a warmed update separately so producer costs never scale with site count.
            measurements = []
            with tile_ops.projection_workers(plan) as (pool, _):
                prepare = tile_ops.PrepareTile(
                    mol, basis.pairs[:c], basis.scale[:c], x_max, plan, cfg, pool, 0.125
                )
                for position in (0.25, 0.72) if large else (1 / 3,):
                    first = min(len(points) - q, int(position * len(points) // q) * q)
                    inputs = prepare(points[first : first + q], weights[first : first + q])
                    if inputs[1] is None:
                        continue
                    acc = tile_ops.accumulator(x[:, :sample], c, trial, d)
                    acc.update(*inputs[:3])
                    if d is not None:
                        d.ready(acc.raw)
                    t = time.perf_counter()
                    acc.update(*inputs[:3])
                    if d is not None:
                        d.ready(acc.raw)
                    contraction = (time.perf_counter() - t) * r / (sample * count)
                    measurements.append((inputs[3] + inputs[4], contraction))
                    del acc, inputs
                del prepare
            if not measurements:
                continue
            prep, contraction = map(float, np.mean(measurements, axis=0))
            seconds = max(prep, contraction) if ahead else prep + contraction
            score = q / (seconds * math.ceil(p / c))
            trials.append(
                dict(
                    plan=asdict(plan),
                    points_per_s=score,
                    prepare_s=prep,
                    contraction_estimate_s=contraction,
                    pilot_s=time.perf_counter() - start,
                )
            )
            runtime.say(
                f"{device.upper()} pilot | workers={workers}, lookahead={ahead}, q={q}, rows={b}, products={c:,}, compression={compress}, "
                f"{score:.1f} estimated points/s across all products"
            )
        except Exception as exc:
            if d is None or not (
                runtime.gpu_oom_error(exc) or isinstance(exc, runtime.CPUFallbackRequired)
            ):
                raise
            runtime.say(f"GPU trial rejected: {exc}")
            gc.collect()
    if not trials:
        raise MemoryError("Insufficient memory for the all-site projection pilot.")
    trials.sort(key=lambda t: t["points_per_s"], reverse=True)
    cpu = next(tile_ops.TilePlan(**t["plan"]) for t in trials if t["plan"]["device"] == "cpu")
    best = tile_ops.TilePlan(**trials[0]["plan"])
    info = dict(
        request=key, plan=asdict(best), cpu_plan=asdict(cpu), pilots=trials, host_budget=host
    )
    storage.atomic_json(folder / "tile_plan.json", info)
    runtime.say("Selected " + tile_ops.plan_description(best) + f", prepared window={best.window}")
    return best, cpu, info


def save_interval(seconds, size, previous=None):
    # Allow at most one hour between saves. The first interval uses the checkpoint size.
    estimate = size / (160 * 2**20) if previous is None else previous
    return min(3600.0, max(seconds, 12 * estimate))


def integrate(
    mol,
    x,
    pairs,
    scale,
    points,
    weights,
    x_max,
    plan,
    cfg,
    gpu,
    folder,
    key,
    label,
    saved,
    done,
    slot,
):
    """All rows reach the same quadrature prefix before a checkpoint can be published."""
    r, p = x.shape[1], len(pairs)
    q = plan.points
    origin = done
    host = None
    resident = []
    jobs = []
    if plan.device == "gpu":
        jobs = device_ranges(
            gpu_engines(gpu, runtime.RESOURCE_POLICY), x.shape[0], r, p, q, plan.rows, plan.staging
        )
        if not jobs:
            raise runtime.CPUFallbackRequired("No device can hold a minimum site block.")
    rotates = not all_resident(jobs, x.shape[0], p, q, plan.rows, plan.staging)
    devs = [ProjectionDevice(engine) for engine, _ in jobs]
    if rotates:
        host = np.zeros((r, p)) if saved is None else np.array(saved, order="C")
    elif jobs:
        for (engine, bands), dev in zip(jobs, devs):
            local = []
            with engine.jax.default_device(engine.device):
                for s in bands:
                    acc = tile_ops.Accumulator(
                        x[:, s], p, plan, dev, None if saved is None else saved[s]
                    )
                    local.append((s, acc))
            resident.append(local)
    else:
        acc = tile_ops.Accumulator(x, p, plan, None, saved)
        host = acc.raw
    # Keep all local X slices across windows when they fit next to one accumulator.
    # A retried plan uses the smaller staging budget to limit cache growth too.
    xcache = [{} for _ in jobs]

    def read_rows(a, b):
        if host is not None:
            return host[a:b]
        parts = [
            obj.rows(max(a, s.start) - s.start, min(b, s.stop) - s.start)
            for local in resident
            for s, obj in local
            if s.start < b and s.stop > a
        ]
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

    def run_job(index, packets):
        engine, bands = jobs[index]
        dev = devs[index]
        with engine.jax.default_device(engine.device):
            b = plan.rows
            max_rows = max(math.ceil((s.stop - s.start) / b) * b for s in bands)
            temporary = 8 * (6 * q * (x.shape[0] + p + b) + 6 * b * (x.shape[0] + p + q))
            cache_bytes = 8 * max_rows * x.shape[0] * len(bands)
            available = min(
                int(0.90 * engine.space), (3 if rotates else 6) * plan.staging // len(jobs)
            )
            cache_all = cache_bytes + 8 * max_rows * p + temporary <= available
            if len(bands) > 1:
                if rotates:
                    occupied = (
                        cache_bytes if cache_all else 8 * max_rows * x.shape[0]
                    ) + 8 * max_rows * p
                else:
                    occupied = 8 * max_rows * (x.shape[0] + p) * len(bands)
                dev.cache_packets(packets, max(0, available - occupied - temporary))
            for j, stripe in enumerate(bands):
                runtime.check_cancel()
                if rotates:
                    obj = tile_ops.Accumulator(
                        x[:, stripe], p, plan, dev, host[stripe], xcache[index].get(j)
                    )
                    if cache_all:
                        xcache[index][j] = obj.dev_x
                else:
                    obj = resident[index][j][1]
                for step, packet in enumerate(packets):
                    obj.update(*packet)
                    if step % 2 == 1:
                        dev.ready(obj.raw)
                        if rotates:
                            runtime.progress_update(
                                f"band{index}",
                                f"{engine.label} | site band {j + 1}/{len(bands)} | "
                                f"tile {step + 1}/{len(packets)} in current window",
                            )
                dev.ready(obj.raw)
                if rotates:
                    for chunk in slices(stripe.stop - stripe.start, plan.rows):
                        host[stripe.start + chunk.start : stripe.start + chunk.stop] = obj.rows(
                            chunk.start, chunk.stop
                        )
                    del obj
            dev.cache_packets((), 0)

    step = (plan.window if rotates else 1) * q
    total_bytes = 8 * r * p
    interval = save_interval(cfg.dual_checkpoint_seconds, total_bytes)
    started = last = time.monotonic()
    wait_s = prepare_s = compress_s = compute_s = save_s = 0.0
    saves = tiles = 0
    elapsed = 0.0
    mode = ("rotating" if rotates else "resident") if jobs else "host"
    runtime.say(
        f"{label} | one producer, {mode}, {sum(len(b) for _, b in jobs) or 1} site bands, "
        f"{step // q} tiles/window, periodic save after {interval:.0f} s of work"
    )
    with (
        tile_ops.projection_workers(plan) as (shells, ahead),
        ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool,
    ):
        prepare = tile_ops.PrepareTile(mol, pairs, scale, x_max, plan, cfg, shells, 0.125)

        def fetch(first):
            packets = []
            prep = comp = 0.0
            for start in range(first, min(first + step, len(points)), q):
                runtime.check_cancel()
                if rotates:
                    runtime.progress_update(
                        "packet_prep",
                        f"CPU preparing window at point {start + 1:,}/{len(points):,}",
                    )
                ids, phi, data, t1, t2 = prepare(
                    points[start : start + q], weights[start : start + q]
                )
                packets.append((ids, phi, data))
                prep += t1
                comp += t2
            return packets, prep, comp

        future = None
        for first in range(done, len(points), step):
            runtime.check_cancel()
            t = time.monotonic()
            packets, prep, comp = fetch(first) if future is None else future.result()
            wait_s += time.monotonic() - t
            prepare_s += prep
            compress_s += comp
            tiles += len(packets)
            stop = min(first + step, len(points))
            future = ahead.submit(fetch, stop) if ahead and stop < len(points) else None
            t = time.monotonic()
            if not jobs:
                for packet in packets:
                    acc.update(*packet)
            elif len(jobs) == 1:
                run_job(0, packets)
            else:
                tasks = [pool.submit(run_job, i, packets) for i in range(len(jobs))]
                for task in tasks:
                    task.result()
            del packets
            compute_s += time.monotonic() - t
            elapsed = time.monotonic() - started
            rate = (stop - origin) / max(elapsed, 1e-9)
            runtime.progress_update(
                "quadrature",
                f"{label} | all sites {stop:,}/{len(points):,} points | {rate:.1f}/s | "
                f"producer wait {wait_s:.1f}s, contraction + transfers {compute_s:.1f}s, saves {save_s:.1f}s | "
                f"panel ETA {(len(points) - stop) / max(rate, 1e-9) / 3600:.2f} h",
                force=first == origin or stop == len(points),
            )
            if stop == len(points) or time.monotonic() - last >= interval:
                t = time.monotonic()
                runtime.say(f"{label} | writing {total_bytes / 2**30:.2f} GiB at {stop:,} points")
                slot = storage.save_partial_projection(
                    folder, key, (r, p), stop, slot, read_rows, plan.rows
                )
                last = time.monotonic()
                dt = last - t
                save_s += dt
                saves += 1
                interval = save_interval(cfg.dual_checkpoint_seconds, total_bytes, dt)
                storage.atomic_json(
                    folder / "profile.json",
                    dict(
                        start=origin,
                        stop=stop,
                        tiles=tiles,
                        site_bands=sum(len(b) for _, b in jobs) or 1,
                        producer_s=prepare_s,
                        compression_s=compress_s,
                        producer_wait_s=wait_s,
                        contraction_and_transfers_s=compute_s,
                        saves=saves,
                        write_bytes=saves * total_bytes,
                        checkpoint_s=save_s,
                        wall_s=last - started,
                        mode=mode,
                        host_to_device_bytes=sum(e.upload_bytes for e, _ in jobs),
                        device_to_host_bytes=sum(e.download_bytes for e, _ in jobs),
                        cached_transfer_bytes=sum(dev.reused for dev in devs),
                    ),
                )
                runtime.say(
                    f"Committed {stop:,}/{len(points):,} in {dt:.1f}s | next interval {interval:.0f}s"
                )
    return np.load(folder / f"partial_rhs_{slot}.npy", mmap_mode="r", allow_pickle=False)
