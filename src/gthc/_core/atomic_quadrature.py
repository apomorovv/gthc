"""Stream the original Becke partition and the three angular rules one atom at a time."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyscf import gto, lib
from pyscf.dft import gen_grid as gg
from pyscf.dft import radi
from threadpoolctl import threadpool_limits

from . import moments, runtime, storage


def atomic_rules(mol, grid, level):
    specs, nodes = {}, {}
    for ia in range(mol.natm):
        label = mol.atom_symbol(ia)
        if label in specs:
            continue
        z = gto.charge(gto.mole._std_symbol_without_ghost(label))
        nr, na = int(gg._default_rad(z, 5)), int(gg._default_ang(z, level))
        specs[label] = (nr, na)
        nodes[label] = np.sort(grid.radi_method(nr, z, ia)[0])
    clouds = grid.gen_atomic_grids(mol, specs, grid.radi_method, 5, grid.prune)
    rules = {}
    for label, (xyz, vol) in clouds.items():
        rad = nodes[label]
        rr = np.linalg.norm(xyz, axis=1)
        shell = np.searchsorted(0.5 * (rad[:-1] + rad[1:]), rr).astype(np.int32)
        if not np.allclose(rr, rad[shell], rtol=1e-11, atol=1e-12):
            raise ArithmeticError("Radial-shell assignment failed")
        rules[label] = (xyz, vol, shell, len(rad))
    return rules


def adaptive(mol, tolerance, folder):
    target = folder / "quadrature.npz"
    if target.exists():
        return target
    grid = gg.Grids(mol)
    if grid.radii_adjust not in (
        radi.treutler_atomic_radii_adjust,
        radi.becke_atomic_radii_adjust,
        None,
    ) or grid.becke_scheme not in (gg.original_becke, getattr(gg, "becke_lko", None)):
        return moments.adaptive_quadrature(mol, tolerance, folder)
    fn = (
        gg.libdft.VXCgen_grid
        if grid.becke_scheme == gg.original_becke
        else gg.libdft.VXCgen_grid_lko
    )
    centers = np.ascontiguousarray(mol.atom_coords())
    nat = mol.natm
    charge = mol.atom_charges()
    # Treutler/Becke atomic-radius corrections depend only on the two elements.
    # Compute the same table as PySCF once and share it across atoms and rules.
    if grid.radii_adjust is None or grid.atomic_radii is None:
        ptr_adjust = ct.c_void_p()
    else:
        f = grid.radii_adjust(mol, grid.atomic_radii)
        _, first, inv = np.unique(charge, return_index=True, return_inverse=True)
        small = np.array([[f(int(i), int(j), 0.0) for j in first] for i in first])
        adjust = np.ascontiguousarray(small[inv[:, None], inv[None, :]])
        ptr_adjust = ct.c_void_p(adjust.ctypes.data)
    rules = {
        name: atomic_rules(mol, grid, level)
        for name, level in [("fine", 5), ("medium_angle", 3), ("coarse_angle", 1)]
    }
    patterns = moments.atom_products(mol)
    files = [folder / f"atom_{i:04d}.npz" for i in range(nat)]

    def measure(i):
        runtime.check_cancel()
        if files[i].is_file():
            return
        probe = moments.IntegralProbes(mol, *patterns[i])
        local = {}
        stats = {}
        for name, rule in rules.items():
            dx, vol, shell, nr = rule[mol.atom_symbol(i)]
            xyz = dx + centers[i]
            wt = np.empty(len(xyz))
            for start in range(0, len(xyz), 2048):
                sl = slice(start, start + 2048)
                pts = np.asfortranarray(xyz[sl])
                count = len(pts)
                p = np.empty((nat, count))
                fn(
                    ct.c_void_p(p.ctypes.data),
                    ct.c_void_p(pts.ctypes.data),
                    ct.c_void_p(centers.ctypes.data),
                    ptr_adjust,
                    ct.c_int(nat),
                    ct.c_int(count),
                )
                wt[sl] = vol[sl] * p[i] * (1.0 / p.sum(axis=0))
            if not np.isfinite(wt).all():
                raise ArithmeticError(f"Invalid weights on atom {i}")
            keep = wt != 0
            local[name] = xyz[keep], wt[keep], shell[keep], nr
            stats[name] = [moments.shell_moments(local[name], probe)]
        absolute = stats["fine"][0][1]
        scale = np.maximum(absolute, max(1e-300, absolute.max() * 1e-12))
        choices, _ = moments.choose_angular(stats, 0, scale, tolerance)
        coords = []
        weights = []
        for key in np.unique(choices):
            x, y, ids, _ = local[key]
            take = choices[ids] == key
            coords.append(x[take])
            weights.append(y[take])
        storage.atomic_npz(
            files[i],
            x=np.concatenate(coords),
            w=np.concatenate(weights),
            fine=len(local["fine"][1]),
        )

    # Each Becke worker owns an atom-by-point buffer and its local shell probes.
    worker_bytes = 8 * 2048 * (nat + 512) + 64 * 2**20
    workers = max(
        1, min(runtime.CPU_THREADS, nat, runtime.host_available_bytes() // (2 * worker_bytes))
    )
    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(
            max_workers=workers,
            initializer=lambda: lib.num_threads(max(1, runtime.CPU_THREADS // workers)),
        ) as pool,
    ):
        for i, _ in enumerate(pool.map(measure, range(nat)), 1):
            runtime.progress_update(
                "atom_rules", f"Adaptive quadrature atoms {i}/{nat}", force=i == nat
            )
    xyz = []
    wt = []
    fine = 0
    for file in files:
        with np.load(file) as atom:
            xyz.append(atom["x"])
            wt.append(atom["w"])
            fine += int(atom["fine"])
    x = np.concatenate(xyz)
    w = np.concatenate(wt)
    del xyz, wt
    order = moments.spatial_order(x, min(1024, len(w)))
    x = x[order]
    w = w[order]
    storage.atomic_npz(
        target, coords=x, weights=w, fine_count=fine, fingerprint=storage.array_digest(x, w)
    )
    for file in files:
        file.unlink(missing_ok=True)
    runtime.say(f"Adaptive quadrature uses {len(w):,} of {fine:,} fine-rule points")
    return target
