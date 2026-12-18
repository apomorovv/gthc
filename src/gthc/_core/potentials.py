"""Tabulate selected Coulomb potentials with a calibrated PySCF integral kernel."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyscf import gto, lib

from . import runtime
from .integrals import ProductIntegrals, compile_metric, shell_layout
from .runtime import check_cancel, say
from .storage import atomic_json, read_json

FAST_POINT = None
POTENTIAL_ENGINE = "int3c2e"


def charge_potentials(source, coords, out, executor, groups):
    """Evaluate every selected product potential in a few balanced native jobs."""
    mol = source.mol
    name = "int3c2e_cart" if mol.cart else "int3c2e_sph"
    charges = gto.fakemol_for_charges(np.ascontiguousarray(coords))
    atm, bas, env = gto.mole.conc_env(
        mol._atm, mol._bas, mol._env, charges._atm, charges._bas, charges._env
    )
    loc = np.r_[source.loc, source.loc[-1] + charges.ao_loc_nr()[1:]]
    intor = gto.moleintor
    if source._point_opt is None:
        source._point_opt = intor.make_cintopt(mol._atm, mol._bas, mol._env, name)
    point_shells = (mol.nbas, mol.nbas + charges.nbas)

    def evaluate(strips):
        for strip in strips:
            values = intor.getints(
                name,
                atm,
                bas,
                env,
                strip.shells + point_shells,
                ao_loc=loc,
                cintopt=source._point_opt,
            )
            out[:, strip.ids] = values[strip.i, strip.j].T

    for _ in executor.map(evaluate, groups):
        check_cancel()


def point_grid_potentials(source, points, out, executor, groups):
    """Evaluate <mu|1/|r-q||nu> for a whole coordinate tile in each shell strip."""
    mol = source.mol
    name = mol._add_suffix("int1e_grids")
    env = np.r_[mol._env, np.asarray(points, dtype=float).ravel()]
    env[gto.mole.PTR_GRIDS], env[gto.mole.NGRIDS] = len(mol._env), len(points)
    import ctypes as ct

    if getattr(source, "_grid_args", None) is None:
        layout = shell_layout(mol, source.pairs)
        optimizer = gto.moleintor.make_cintopt(mol._atm, mol._bas, env, name)
        integral = ct.cast(getattr(gto.moleintor.libcgto, name), ct.c_void_p)
        source._grid_args = (layout, optimizer, integral)
    layout, optimizer, integral = source._grid_args
    num_groups = len(layout[0])
    if getattr(source, "_jobs", None) is None:
        # Keep adjacent shells together and submit heavy batches first.
        shells = layout[0]
        nprim = np.array([mol.bas_nprim(i) for i in range(mol.nbas)])
        costs = layout[1].prod(axis=1) * nprim[shells[:, 0]] * nprim[shells[:, 1]]
        prefix = np.r_[0, np.cumsum(costs, dtype=np.int64)]
        tasks = min(num_groups, max(1, 4 * len(groups)))
        cuts = np.unique(
            np.r_[0, np.searchsorted(prefix, np.linspace(0, prefix[-1], tasks + 1)), num_groups]
        )
        jobs = list(zip(cuts[:-1], cuts[1:]))
        source._jobs = sorted(jobs, key=lambda v: prefix[v[1]] - prefix[v[0]], reverse=True)
    args = [
        integral,
        optimizer,
        mol._atm.ctypes.data,
        mol.natm,
        mol._bas.ctypes.data,
        mol.nbas,
        env.ctypes.data,
        *(a.ctypes.data for a in layout),
        out.ctypes.data,
        len(points),
    ]
    if not out.flags.f_contiguous or out.dtype != np.float64:
        raise ValueError("Point-potential output must be Fortran-contiguous float64.")

    def fill(bounds):
        first, stop = map(int, bounds)
        if FAST_POINT(*args, first, stop):
            raise MemoryError("libcint point-potential buffer allocation failed")

    for _ in executor.map(fill, source._jobs):
        check_cancel()


def tabulate_product_potentials(source, coords, out, executor, groups):
    if POTENTIAL_ENGINE == "int1e_grids":
        point_grid_potentials(source, coords, out, executor, groups)
    else:
        charge_potentials(source, coords, out, executor, groups)


def choose_potential(mol, pairs, scales, folder):
    global FAST_POINT, POTENTIAL_ENGINE
    FAST_POINT, POTENTIAL_ENGINE = None, "int3c2e"
    native = compile_metric(folder)
    if not native or not hasattr(gto.moleintor.libcgto, mol._add_suffix("int1e_grids")):
        return
    FAST_POINT = native[1]
    marker = folder / "potential_pilot.json"
    if marker.is_file():
        POTENTIAL_ENGINE = read_json(marker)["potential"]
        return
    ids = np.linspace(0, len(pairs) - 1, min(192, len(pairs)), dtype=int)
    pairs, scale = pairs[ids], scales[ids]
    src = ProductIntegrals(mol, pairs)
    decision = {"potential": "int3c2e"}
    rng = np.random.default_rng(97)
    c = mol.atom_coords()
    pts = c[np.arange(641) % len(c)] + rng.normal(size=(641, 3)) * np.linspace(0.1, 3, 641)[:, None]
    workers = min(runtime.CPU_THREADS, len(src.strips))
    groups = [src.strips[i::workers] for i in range(workers)]
    a = np.empty((len(pts), len(pairs)), order="F")
    b = np.empty_like(a)
    timings = [[], []]
    with ThreadPoolExecutor(
        max_workers=workers, initializer=lambda: lib.num_threads(1)
    ) as executor:
        for order in ((0, 1), (1, 0), (0, 1)):
            for i in order:
                f, out = (charge_potentials, a) if i == 0 else (point_grid_potentials, b)
                start = time.perf_counter()
                f(src, pts, out, executor, groups)
                timings[i].append(time.perf_counter() - start)
    err = float(np.linalg.norm((a - b) / scale) / max(np.linalg.norm(a / scale), 1e-300))
    ta, tb = (float(np.median(x)) for x in timings)
    if np.isfinite(err) and err < 1e-10 and tb <= ta:
        POTENTIAL_ENGINE = "int1e_grids"
    decision.update(potential=POTENTIAL_ENGINE, charge_s=ta, point_s=tb, point_normalized_rel=err)
    say(
        f"Potential pilot  charge {ta:.3f}s, grid integral {tb:.3f}s, "
        f"scaled relative difference {err:.2e}. Using {POTENTIAL_ENGINE}."
    )
    atomic_json(marker, decision)
