"""Accumulate the projection panel by panel, checkpointing each completed prefix."""

import gc
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import runtime, storage
from .runtime import (
    CPUFallbackRequired,
    TileDevice,
    check_cancel,
    gpu_oom_error,
    live_stage,
    progress_update,
    resource_limits,
    say,
)
from .storage import (
    array_digest,
    atomic_json,
    atomic_npy,
    cache_key,
    cache_writer,
    clear_partial_projection,
    commit_matrix,
    install,
    load_partial_projection,
    read_json,
    resumable_matrix,
    save_partial_projection,
)
from .tiles import (
    PrepareTile,
    ProjectionMismatch,
    accumulator,
    memory_for,
    plan_description,
    projection_workers,
    smaller_gpu_plan,
    tune_projection,
)
from .worksets import slices


def multiply(a, b):
    return a @ b


def triangular_whiten(lower, panel):
    from jax.scipy.linalg import solve_triangular

    return solve_triangular(lower, panel.T, lower=True).T


def whiten_rhs(raw, basis, H, done, policy, gpu, path, key):
    r, p = raw.shape
    _, space = resource_limits(policy, gpu)
    width = min(r, policy.tile(p + basis.rank, arrays=4, maximum=8192))
    room = space - 2 * basis.factor.nbytes
    device = gpu if room > 64 * (p + basis.rank) * min(width, 128) else None
    if device is not None:
        width = max(1, min(width, room // (64 * (p + basis.rank))))
    tiles = TileDevice(device, "auto")
    factor = None
    for first in range(done, r, width):
        check_cancel()
        stop = min(first + width, r)
        panel = np.ascontiguousarray(raw[first:stop])

        def accelerated():
            nonlocal factor
            if factor is None:
                factor = device.array(basis.factor)
            batch = device.pad(device.array(panel), (width, p))
            op = triangular_whiten if basis.cholesky else multiply
            args = (factor, batch) if basis.cholesky else (batch, factor)
            return device.host(device.call("whiten_selected", op, *args)[: len(panel)])

        H[first:stop] = tiles.run(
            "selected_whitening",
            lambda: basis.whiten(panel),
            accelerated if device else None,
        )
        commit_matrix(path, H, key, stop)
        progress_update("whitening", f"Whitened {stop:,}/{r:,} rows", force=stop == r)
    backend = tiles.choices.get("selected_whitening", "cached")
    say(f"Selected-product whitening backend {backend}")
    return backend


def project_slab(
    mol,
    X,
    pairs,
    scale,
    points,
    weights,
    x_max,
    plan,
    cpu_plan,
    cfg,
    gpu,
    folder,
    key,
    label,
    record_plan,
    seed=None,
):
    shape = X.shape[1], len(pairs)

    def integrate(schedule):
        saved, done, slot = load_partial_projection(folder, key, shape, len(points))
        if seed is not None and seed[1] > done:
            saved, done = seed
        if done == len(points):
            return saved
        if schedule.window:
            from . import windows

            return windows.integrate(
                mol,
                X,
                pairs,
                scale,
                points,
                weights,
                x_max,
                schedule,
                cfg,
                gpu,
                folder,
                key,
                label,
                saved,
                done,
                slot,
            )
        start_point = done
        say(
            f"{label} | {plan_description(replace(schedule, products=len(pairs)))} | starting at {done:,}/{len(points):,}"
        )
        acc = accumulator(X, len(pairs), schedule, gpu if schedule.device == "gpu" else None, saved)
        q = schedule.points
        from .windows import save_interval

        interval = save_interval(cfg.dual_checkpoint_seconds, 8 * math.prod(shape))
        tick = started = time.monotonic()
        with projection_workers(schedule) as (shells, ahead):
            prepare = PrepareTile(mol, pairs, scale, x_max, schedule, cfg, shells, 0.125)

            def fetch(i):
                check_cancel()
                return prepare(points[i : i + q], weights[i : i + q])[:3]

            pending = None
            for first in range(done, len(points), q):
                inputs = fetch(first) if pending is None else pending.result()
                stop = min(first + q, len(points))
                # A single producer owns PrepareTile and its native shell optimizer.
                pending = (
                    ahead.submit(fetch, stop)
                    if ahead is not None and acc.checked and stop < len(points)
                    else None
                )
                acc.update(*inputs)
                speed = (stop - start_point) / max(1e-9, time.monotonic() - started)
                progress_update(
                    "quadrature",
                    f"{label} | {schedule.device} integrated "
                    f"{stop:,}/{len(points):,} points ({speed:,.0f}/s)",
                    force=stop == len(points) or first == done,
                )
                if stop == len(points) or time.monotonic() - tick >= interval:
                    writing = time.monotonic()
                    slot = save_partial_projection(
                        folder, key, shape, stop, slot, acc.rows, schedule.rows
                    )
                    say(f"{label} | checkpoint saved at {stop:,}/{len(points):,} quadrature points")
                    tick = time.monotonic()
                    interval = save_interval(
                        cfg.dual_checkpoint_seconds, 8 * math.prod(shape), tick - writing
                    )
        return np.load(folder / f"partial_rhs_{slot}.npy", mmap_mode="r")

    while True:
        try:
            return integrate(plan), plan
        except Exception as exc:
            if plan.device == "cpu" or not (
                gpu_oom_error(exc) or isinstance(exc, CPUFallbackRequired)
            ):
                raise
            reason = str(exc)
            new_plan = (
                None if isinstance(exc, ProjectionMismatch) else smaller_gpu_plan(plan, shape[1])
            )
            if plan.window:
                if isinstance(exc, ProjectionMismatch) or plan.staging // 2 < 8 * plan.rows * max(
                    X.shape[0], shape[1]
                ):
                    new_plan = None
                    cpu_plan = replace(
                        cpu_plan,
                        points=min(plan.points, cpu_plan.points),
                        rows=min(plan.rows, cpu_plan.rows),
                        products=plan.products,
                        window=1,
                    )
                else:
                    new_plan = replace(
                        plan, staging=plan.staging // 2, window=max(1, plan.window // 2)
                    )
        # integrate()'s stack and incomplete buffers are gone before the retry.
        gc.collect()
        plan = new_plan or cpu_plan
        h, g = memory_for(
            *X.shape,
            plan.points,
            plan.rows,
            plan.products,
            plan.device,
            plan.lookahead,
            plan.stream_cols,
            plan.cache_x,
            plan.shards,
        )
        plan = replace(plan, host_bytes=h, device_bytes=g) if new_plan is not None else cpu_plan
        say(f"{label} | retry from committed data after {reason}. Next: {plan_description(plan)}")
        record_plan(plan, reason)


class RawProjection:
    """View independently committed physical-product columns in the current basis order."""

    def __init__(self, columns, pairs, sites):
        self.shape = (sites, len(pairs))
        grouped = {}
        for dest, pair in enumerate(pairs):
            path, source = columns[tuple(map(int, pair))]
            grouped.setdefault(path, ([], []))[0].append(dest)
            grouped[path][1].append(source)
        self.panels = [
            (np.load(path, mmap_mode="r", allow_pickle=False), np.asarray(to), np.asarray(fr))
            for path, (to, fr) in grouped.items()
        ]

    def __getitem__(self, rows):
        out = np.empty((rows.stop - rows.start, self.shape[1]))
        for block, to, fr in self.panels:
            if (
                len(to) == self.shape[1]
                and block.shape[1] == len(to)
                and np.array_equal(fr, np.arange(len(to)))
            ):
                return block[rows]
            if to[-1] - to[0] + 1 == len(to) and np.array_equal(fr, np.arange(len(fr))):
                out[:, to[0] : to[-1] + 1] = block[rows]
            else:
                out[:, to] = block[rows][:, fr]
        return out


def available_columns(folder, sites):
    columns = {}
    for marker in sorted(folder.glob("panel_*/complete.json")):
        root = marker.parent
        try:
            info = read_json(marker)
            pairs = np.load(root / "pairs.npy", allow_pickle=False)
            path = root / "raw.npy"
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                data.shape != (sites, len(pairs))
                or data.dtype != np.float64
                or pairs.shape != (len(pairs), 2)
                or array_digest(pairs) != info["pair_digest"]
            ):
                continue
            for i, pair in enumerate(pairs):
                columns[tuple(map(int, pair))] = (path, i)
        except (ValueError, OSError, EOFError, KeyError):
            continue
    return columns


def pending_prefixes(shared, basis_pairs, missing, sites, nq):
    """Resolve old and new interrupted panels by physical pair and validated digest."""
    wanted = {tuple(map(int, basis_pairs[i])): int(i) for i in missing}
    candidates = []
    for marker in shared.glob("panel_*/partial_rhs.json"):
        part = marker.parent
        if (part / "complete.json").is_file():
            continue
        try:
            meta = read_json(marker)
            sig = meta["signature"]
            slot = int(meta["slot"])
            if slot not in (0, 1) or part.name != "panel_" + sig[:115]:
                continue
            shape = np.load(part / f"partial_rhs_{slot}.npy", mmap_mode="r").shape
            if len(shape) != 2 or shape[0] != sites:
                continue
            pair_file = part / "pairs.npy"
            if pair_file.is_file():
                pairs = np.load(pair_file, mmap_mode="r")
            else:
                # Older workers wrote pairs.npy only at completion. The active
                # block starts at the first missing column in the ordered basis.
                pairs = np.ascontiguousarray(basis_pairs[missing[: shape[1]]])
            if pairs.shape != (shape[1], 2) or array_digest(pairs) != sig:
                continue
            saved, done, _ = load_partial_projection(part, sig, shape, nq)
            if saved is None or not done:
                continue
            if not pair_file.exists():
                atomic_npy(pair_file, pairs)
            candidates.append((done, part, pairs, saved))
        except (ValueError, OSError, EOFError, KeyError, TypeError):
            continue
    groups = []
    for done, part, pairs, saved in sorted(candidates, key=lambda e: -e[0]):
        indexes, positions = [], []
        for j, pair in enumerate(pairs):
            i = wanted.pop(tuple(map(int, pair)), None)
            if i is not None:
                indexes.append(i)
                positions.append(j)
        if indexes:
            positions = np.asarray(positions)
            for block in np.split(
                np.arange(len(indexes)), np.flatnonzero(np.diff(positions) != 1) + 1
            ):
                groups.append((np.asarray(indexes)[block], saved, int(positions[block[0]]), done))
            say(f"Found committed prefix for {len(indexes):,} products at {done:,}/{nq:,} points.")
    if wanted:
        groups.append((np.fromiter(wanted.values(), dtype=int), None, 0, 0))
    return groups, [item[1] for item in candidates]


def projected_rhs(
    mol,
    X,
    basis,
    quad_path,
    cfg,
    policy,
    gpu,
    folder,
    fit_key,
    shared,
    band_label="site band 1/1",
    all_sites=False,
):
    from types import SimpleNamespace

    r, p = X.shape[1], len(basis.pairs)
    path = folder / "rhs_uncorrected.npy"
    if not all_sites:
        H, done = resumable_matrix(path, (r, basis.rank), fit_key, axis=0, order="C")
    if not all_sites and done == r:
        return dict(whitening="checkpoint", cache_hit=True)
    # Only the ordered basis and its metric affect whitening. The raw integral of
    # one physical AO product depends solely on that product, X and the quadrature.
    with cache_writer(shared):
        columns = available_columns(shared, r)
        missing = np.asarray(
            [i for i, pair in enumerate(basis.pairs) if tuple(map(int, pair)) not in columns],
            dtype=int,
        )
        cached = p - len(missing)
        say(
            f"Projection uses {cached:,} saved AO-product columns and integrates {len(missing):,} new columns."
        )
        if len(missing):
            pending = SimpleNamespace(pairs=basis.pairs[missing], scale=basis.scale[missing])
            with np.load(quad_path, allow_pickle=False) as z:
                points, weights = z["coords"], z["weights"]
            x_max = np.maximum(X.max(axis=1), -X.min(axis=1))
            with live_stage("Time CPU and GPU schedules and check production memory"):
                from . import windows

                tuner = windows.choose if all_sites else tune_projection
                plan, cpu_plan, info = tuner(
                    mol,
                    X,
                    pending,
                    points,
                    weights,
                    cfg,
                    policy,
                    gpu,
                    folder,
                    cache_key(fit_key, array_digest(missing)),
                    x_max,
                )

            def record_plan(new_plan, reason):
                info.update(plan=asdict(new_plan), recovered=True, recovery_reason=reason)
                atomic_json(folder / "tile_plan.json", info)

            batches, old_parts = pending_prefixes(shared, basis.pairs, missing, r, len(points))
            committed = cached
            panel_number = 0
            for group, prior, offset, prefix in batches:
                start = 0
                while start < len(group):
                    # Balance fresh panels. Keep the inherited prefix with any
                    # child columns when memory or a new machine changes width.
                    left = len(group) - start
                    width = math.ceil(left / math.ceil(left / plan.products))
                    ids = group[start : start + width]
                    pairs = np.ascontiguousarray(basis.pairs[ids])
                    digest = array_digest(pairs)
                    part = shared / ("panel_" + digest[:115])
                    part.mkdir(exist_ok=True)
                    atomic_npy(part / "pairs.npy", pairs)
                    seed = (
                        (prior[:, offset + start : offset + start + width], prefix)
                        if prior is not None
                        else None
                    )
                    panel_number += 1
                    title = (
                        f"{band_label} | panel {panel_number} ({len(pairs):,} products, "
                        f"{committed:,}/{p:,} columns committed)"
                    )
                    vals, plan = project_slab(
                        mol,
                        X,
                        pairs,
                        basis.scale[ids],
                        points,
                        weights,
                        x_max,
                        plan,
                        cpu_plan,
                        cfg,
                        gpu,
                        part,
                        digest,
                        title,
                        record_plan,
                        seed,
                    )
                    # A migrated prefix may itself be complete. Its column slice
                    # can refer to a larger parent file, so install only the slice.
                    if seed is not None and prefix == len(points) and vals is seed[0]:
                        atomic_npy(part / "raw.npy", vals)
                    else:
                        install(Path(vals.filename), part / "raw.npy")
                    atomic_json(
                        part / "complete.json",
                        dict(pair_digest=digest, points=len(points), sites=r),
                    )
                    del vals
                    clear_partial_projection(part)
                    for i, pair in enumerate(pairs):
                        columns[tuple(map(int, pair))] = (part / "raw.npy", i)
                    start += width
                    committed += width
            for parent in old_parts:
                # A raw-cache directory can be shared by several product bases.
                # Remove a parent prefix only once every one of its pairs is safe.
                if all(tuple(map(int, pair)) in columns for pair in np.load(parent / "pairs.npy")):
                    clear_partial_projection(parent)
        raw = RawProjection(columns, basis.pairs, r)
        if all_sites:
            return dict(
                raw_columns_reused=cached,
                raw_columns_integrated=len(missing),
                cache_hit=bool(cached),
            ), raw
        with live_stage("Whiten the projection in the selected Coulomb metric"):
            backend = whiten_rhs(raw, basis, H, done, policy, gpu, path, fit_key)
    return dict(
        raw_columns_reused=cached,
        raw_columns_integrated=len(missing),
        cache_hit=bool(cached),
        whitening=backend,
    )


def banded_projection(mol, x, aux, quad, policy, gpu, folder, fit_key, raw_cache):
    """Reuse committed site ranges and adapt uncommitted bands to a changed allocation."""

    path = folder / "rowbands.json"
    row_bytes = 8 * (mol.nao + aux.rank + 2 * len(aux.pairs))
    current = max(1, min(x.shape[1], int(0.82 * policy.host_budget() / row_bytes)))
    if 1024 <= current < x.shape[1]:
        current = 1024 * (current // 1024)
    old = storage.read_json(path) if path.is_file() else {}
    previous = old.get("width", current)
    width = min(previous, current)  # preserve running tiles across ordinary fluctuations
    if current >= 2 * previous:
        width = current
    marker = folder / "rhs_uncorrected.json"
    meta = storage.read_json(marker) if marker.is_file() else {}
    cut = 0
    if meta.get("signature") == fit_key:
        try:
            existing = storage.array(folder / "rhs_uncorrected.npy")
            completed = int(meta.get("completed", 0))
            if (
                existing.shape == (x.shape[1], aux.rank)
                and existing.dtype == np.float64
                and 0 <= completed <= len(existing)
            ):
                cut = completed
        except (ValueError, OSError, TypeError, EOFError):
            pass
    prior_start = old.get("start", 0)
    anchor = (cut if width != previous else prior_start) if cut else 0
    storage.atomic_json(path, dict(width=width, start=anchor))
    bands = [slice(i, min(i + width, x.shape[1])) for i in range(anchor, x.shape[1], width)]
    if len(bands) == 1 and bands[0].start == 0:
        details = projected_rhs(
            mol, x, aux, quad, runtime.cfg, policy, gpu, folder, fit_key, raw_cache
        )
        return dict(details, projection_bands=1)
    dest = folder / "rhs_uncorrected.npy"
    total, done = storage.resumable_matrix(dest, (x.shape[1], aux.rank), fit_key, axis=0, order="C")
    cache_hits = []
    for i, sl in enumerate(bands):
        if sl.stop <= done:
            continue
        runtime.check_cancel()
        local = folder / f"site_rows_{sl.start}_{sl.stop}"
        local.mkdir(exist_ok=True)
        runtime.say(f"Adaptive projection site band {i + 1}/{len(bands)}")
        token = f"sites_{sl.start}_{sl.stop}"
        details = projected_rhs(
            mol,
            x[:, sl],
            aux,
            quad,
            runtime.cfg,
            policy,
            gpu,
            local,
            storage.cache_key(fit_key, token),
            raw_cache / token,
            band_label=f"site band {i + 1}/{len(bands)}",
        )
        block = storage.array(local / "rhs_uncorrected.npy")
        for piece in slices(sl.stop - sl.start, 512):
            total[sl.start + piece.start : sl.start + piece.stop] = block[piece]
        storage.commit_matrix(dest, total, fit_key, sl.stop)
        del block
        cache_hits.append(bool(details.get("cache_hit")))
        (local / "rhs_uncorrected.npy").unlink(missing_ok=True)
    return dict(projection_bands=len(bands), cache_hit=bool(cut) or any(cache_hits))
