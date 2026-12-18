"""Form and factor the regularized AO-pair grid metric in RAM or in disk tiles."""

import numpy as np
from scipy import linalg

from . import runtime, storage
from .worksets import slices


def gram(a, b):
    return (a.T @ b) ** 2


def tile_valid(path, si, sj):
    try:
        expected = (si.stop - si.start, sj.stop - sj.start)
        a = storage.array(path)
        return a.shape == expected and a.dtype == np.float64
    except (ValueError, EOFError, OSError):
        return False


def chol_device(a):
    import jax

    return jax.lax.linalg.cholesky(a, symmetrize_input=False)


def tilefile(folder, i, j):
    return folder / f"L_{i:04d}_{j:04d}.npy"


def diagonal_chol(a):
    lower, info = linalg.lapack.dpotrf(np.asfortranarray(a), lower=1, overwrite_a=True, clean=1)
    if info:
        raise ArithmeticError(f"Grid Cholesky failed at minor {info}")
    return lower


def fixed_gram(x, parts, g, tiles, gpu, policy):
    """Build lower blocks with one accelerator shape, including the edge panels."""
    width = parts[0].stop
    space = runtime.resource_limits(policy, gpu)[1]
    device = gpu if 5 * 8 * width * width < space else None
    if device is None:
        for part in parts:
            runtime.check_cancel()
            g[part.start :, part] = gram(x[:, part.start :], x[:, part])
        tiles.choices["fixed_grid_gram"] = "cpu"
        return
    resident = {}
    keep = device is not None and 2 * x.nbytes + 5 * 8 * width * width < space

    def panel(i):
        if i in resident:
            return resident[i]
        d = device.pad(device.array(x[:, parts[i]]), (x.shape[0], width))
        if keep:
            resident[i] = d
        return d

    for j, sj in enumerate(parts):
        if tiles.choices.get("fixed_grid_gram") == "cpu":
            runtime.check_cancel()
            g[sj.start :, sj] = gram(x[:, sj.start :], x[:, sj])
            continue
        for i in range(j, len(parts)):
            runtime.check_cancel()
            si = parts[i]

            def device_gram():
                block = device.call("fixed_grid_gram", gram, panel(i), panel(j))
                return device.host(block[: si.stop - si.start, : sj.stop - sj.start])

            g[si, sj] = tiles.run(
                "fixed_grid_gram",
                lambda: gram(x[:, si], x[:, sj]),
                device_gram if device is not None else None,
            )
        runtime.progress_update(
            "gram_cols",
            f"Grid metric block column {j + 1}/{len(parts)}",
            force=j + 1 == len(parts),
        )


def factor_grid(x, folder, opt, policy, gpu):
    folder.mkdir(exist_ok=True)
    planfile = folder / "layout.json"
    r = x.shape[1]
    if planfile.exists():
        layout = storage.read_json(planfile)
    else:
        ram = policy.host_budget()
        mode = opt["mode"]
        if mode == "auto":
            mode = (
                "in-core"
                if 2.4 * 8 * r * r + x.nbytes + 12 * r * opt["target_k"] < 0.9 * ram
                else "out-of-core"
            )
        # Dense LAPACK calls with 32-bit array offsets are unsafe above this size.
        if r * r > np.iinfo(np.int32).max:
            mode = "out-of-core"
        if mode == "in-core" and 1.3 * 8 * r * r > ram:
            raise MemoryError(
                "The requested in-core factor exceeds available RAM. Use the auto mode."
            )
        width = min(r, opt["block"] or min(4096, max(256, 256 * int((ram / 160) ** 0.5 / 256))))
        layout = dict(mode=mode, block=width, r=r, shift=runtime.cfg.ridge_relative)
        storage.atomic_json(planfile, layout)
    # Every X column has unit Euclidean norm. The relative ridge is times max G_ii.
    maxnorm = max(float(np.einsum("ij,ij->j", x[:, s], x[:, s]).max()) for s in slices(r, 1024))
    shift = layout["shift"] * maxnorm**2
    width = layout["block"]
    parts = slices(r, width)
    tiles = runtime.TileDevice(gpu, "auto")
    previous = (
        storage.read_json(folder / "factor.json") if (folder / "factor.json").is_file() else {}
    )
    if layout["mode"] == "in-core" and (folder / "dense.npy").is_file():
        lower = storage.array(folder / "dense.npy")
        diagonal = lower.diagonal()
        if lower.shape != (r, r) or not np.all(np.isfinite(diagonal) & (diagonal > 0)):
            raise ValueError(f"Invalid saved Cholesky factor in {folder}")
        layout["factor_backend"] = previous.get("factor_backend", "cached dense")
        del lower
    if layout["mode"] == "in-core" and not (folder / "dense.npy").exists():
        g = np.empty((r, r), order="F")
        fixed_gram(x, parts, g, tiles, gpu, policy)
        ids = np.arange(r)
        g[ids, ids] += shift
        devspace = runtime.resource_limits(policy, gpu)[1]
        use_gpu = gpu is not None and 4 * g.nbytes < devspace
        if use_gpu:
            try:
                lower = gpu.host(gpu.call("dense_potrf", chol_device, gpu.array(g)))
                if not np.isfinite(lower.diagonal()).all():
                    raise runtime.CPUFallbackRequired("GPU POTRF diagonal")
                layout["factor_backend"] = "jax"
            except Exception as e:
                if not (runtime.gpu_oom_error(e) or isinstance(e, runtime.CPUFallbackRequired)):
                    raise
                use_gpu = False
        if not use_gpu:
            lower = diagonal_chol(g)
            layout["factor_backend"] = "lapack"
        storage.atomic_npy(folder / "dense.npy", lower)
    if layout["mode"] == "out-of-core":
        layout["factor_backend"] = "blocked"
        from .block_chol import factor

        devices = factor(x, folder, parts, shift, policy, gpu)
        tiles.choices["grid_cholesky"] = ", ".join(devices)
    layout.update(shift=shift, backends=tiles.choices or previous.get("backends", {}))
    storage.atomic_json(folder / "factor.json", layout)
    return dict(
        metric_mode=layout["mode"],
        metric_block=width,
        metric_backend=layout["factor_backend"],
        tile_backends=tiles.choices,
        grid_shift=shift,
    )
