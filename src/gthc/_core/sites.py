"""Select atom-centered sites by pivoting the local (S + T) kernel and normalize X."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyscf import dft, lib
from scipy import linalg
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from . import runtime
from .runtime import SEED, check_cancel, host_available_bytes, say
from .storage import atomic_npy, atomic_npz, disk_array


def shell_candidates(mol, atom, pool_size, centres, seed):
    """Place Fibonacci spheres between radii determined by this centre's primitives."""
    start, stop = mol.aoslice_by_atom()[atom, :2]
    exponents = np.concatenate([mol.bas_exp(shell) for shell in range(start, stop)])
    if np.any(exponents <= 0) or not np.all(np.isfinite(exponents)):
        raise ValueError("Gaussian primitive exponents must be finite and positive.")
    nrad = min(pool_size, max(10, int(np.sqrt(pool_size / 2))))
    edges = np.geomspace(0.25 / np.sqrt(exponents.max()), 4 / np.sqrt(exponents.min()), nrad + 1)
    rng = np.random.default_rng(seed + 1009 * atom)
    sizes = np.diff(np.linspace(0, pool_size, nrad + 1, dtype=int))
    points, volumes = [], []
    for inner, outer, number in zip(edges[:-1], edges[1:], sizes):
        k = np.arange(number) + 0.5
        z = 1 - 2 * k / number
        angle = k * np.pi * (3 - np.sqrt(5))
        xy = np.sqrt(1 - z * z)
        sphere = np.column_stack((xy * np.cos(angle), xy * np.sin(angle), z))
        radius = np.sqrt(inner * outer)
        points.append(centres[atom] + radius * Rotation.random(random_state=rng).apply(sphere))
        volumes.append(np.full(number, 4 * np.pi * (outer**3 - inner**3) / (3 * number)))
    coords = np.vstack(points)
    # Distribute each candidate's volume among overlapping atom-centred pools.
    # Accumulate in blocks to limit temporary memory for large molecules.
    volume = np.concatenate(volumes)
    for i in range(0, len(coords), 512):
        x = coords[i : i + 512]
        partition = (0.04 + ((x[:, None, :] - centres) ** 2).sum(axis=2)) ** -2
        volume[i : i + len(x)] *= partition[:, atom] / partition.sum(axis=1)
    return coords, volume


def local_fragment(mol, atom, centres, shells, widths, local_aos):
    """Use the owner's full basis and the nearest complete atom blocks that fit."""
    distance = ((centres - centres[atom]) ** 2).sum(axis=1)
    chosen, size = [atom], widths[atom]
    for other in np.argsort(distance, kind="stable"):
        if other == atom or widths[other] == 0:
            continue
        if size + widths[other] > local_aos:
            break
        chosen.append(other)
        size += widths[other]
    ids = np.concatenate([np.arange(*shells[a]) for a in chosen])
    # A shell view keeps the original contractions, atom labels, ECP and cart convention.
    fragment = mol.copy(deep=False)
    fragment._bas = np.ascontiguousarray(mol._bas[ids])
    return fragment


def kinetic_pivots(fragment, coords, volume, count):
    """Pivot the local AO-pair kernel, forming one column at a time."""
    ao = dft.numint.eval_ao(fragment, coords)
    norm2 = np.einsum("pi,pi->p", ao, ao)
    keep = np.flatnonzero((norm2 > norm2.max() * 1e-13) & (volume > 0))
    if keep.size == 0:
        return keep
    a = np.ascontiguousarray(ao[keep])
    metric = fragment.intor_symmetric("int1e_ovlp") + fragment.intor_symmetric("int1e_kin")
    eig, U = linalg.eigh(metric, check_finite=False)
    live = eig > eig[-1] * 1e-9
    transformed = (a @ U[:, live]) * (eig[live] ** -0.5)
    v = np.sqrt(volume[keep] / volume[keep].max())
    residual = v**2 * (transformed * transformed).sum(axis=1) * (a * a).sum(axis=1)
    peak = residual.max()
    if peak <= 0:
        return keep[:0]
    count = min(int(count), len(keep))
    pivots = np.empty(count, dtype=np.intp)
    L = np.empty((len(keep), count), order="F")
    for j in range(count):
        p = int(np.argmax(residual))
        if residual[p] <= 1e-14 * peak:
            return keep[pivots[:j]]
        column = v * v[p] * (transformed @ transformed[p]) * (a @ a[p])
        column -= L[:, :j] @ L[p, :j]
        L[:, j] = column / np.sqrt(residual[p])
        residual -= L[:, j] ** 2
        pivots[j] = p
        residual[pivots[: j + 1]] = 0.0
    return keep[pivots]


def spatial_sites(mol, budget, seed, local_aos, verbose, folder):
    centres = mol.atom_coords()
    blocks = mol.aoslice_by_atom()
    widths = blocks[:, 3] - blocks[:, 2]
    requested = widths * budget
    quotas = np.floor(requested).astype(int)
    extra = round(requested.sum()) - quotas.sum()
    quotas[np.argsort(quotas - requested, kind="stable")[:extra]] += 1
    active = np.flatnonzero(quotas)
    if not len(active):
        return np.empty((0, 3))

    def select_atom(atom):
        count = quotas[atom]
        check_cancel()
        saved = folder / f"sites_atom_{atom:04d}.npy"
        if saved.is_file():
            chosen = np.load(saved, allow_pickle=False)
        else:
            pool = max(64 * widths[atom], int(np.ceil(2.5 * count)))
            xyz, volume = shell_candidates(mol, atom, pool, centres, seed)
            local = local_fragment(mol, atom, centres, blocks[:, :2], widths, local_aos)
            ids = kinetic_pivots(local, xyz, volume, count)
            chosen = xyz[ids]
            atomic_npy(saved, chosen)
        return chosen

    # Each deterministic atom job uses the original two-thread local BLAS
    # operations. Map preserves the atom order and each job owns its checkpoint.
    inner = min(2, runtime.CPU_THREADS)
    max_pool = max(64 * int(widths.max()), math.ceil(2.5 * int(quotas.max())))
    peak = 8 * max_pool * (int(quotas.max()) + 6 * max(local_aos, int(widths.max())))
    peak += 8 * 512 * mol.natm * 5
    workers = max(
        1,
        min(
            len(active),
            runtime.CPU_THREADS // inner,
            int(0.70 * host_available_bytes() / max(1, peak)),
        ),
    )
    picks, nselected = [], 0
    with (
        threadpool_limits(limits=inner, user_api="blas"),
        ThreadPoolExecutor(max_workers=workers, initializer=lambda: lib.num_threads(inner)) as pool,
    ):
        for atom, chosen in zip(active, pool.map(select_atom, active), strict=True):
            picks.append(chosen)
            nselected += len(chosen)
            if verbose and ((atom + 1) % 8 == 0 or atom == active[-1]):
                say(f"  atom {atom + 1}/{mol.natm}   retained {nselected:,} sites")
    return np.vstack(picks)


def spatial_x(mol, budget, folder):
    """Build a unit AO column for each retained spatial site."""
    file = folder / "X.npy"
    sites = folder / "sites.npz"
    coords = None
    if sites.is_file():
        try:
            with np.load(sites, allow_pickle=False) as data:
                stored = data["coords_bohr"]
                if (
                    stored.ndim == 2
                    and stored.shape[1] == 3
                    and data["norms"].shape == (len(stored),)
                ):
                    coords = stored
            if coords is not None and file.is_file():
                X = np.load(file, mmap_mode="r", allow_pickle=False)
                if X.dtype == np.float64 and X.shape == (mol.nao, len(coords)):
                    say(f"Reuse {len(coords):,} spatial sites")
                    return X
        except (OSError, EOFError, ValueError, KeyError):
            pass
    if coords is None:
        coords = spatial_sites(mol, budget, SEED, 96, True, folder)
    else:
        say(f"Rebuild X on the {len(coords):,} saved sites")
    if not len(coords):
        raise ArithmeticError("The local product kernel retained no sites.")
    temp = folder / "building_X.npy"
    X = disk_array(temp, (mol.nao, len(coords)), order="F")
    norms = np.empty(len(coords))
    for i in range(0, len(coords), 1024):
        check_cancel()
        a = dft.numint.eval_ao(mol, coords[i : i + 1024])
        norm = linalg.norm(a, axis=1)
        if np.any(norm <= 0) or not np.isfinite(norm).all():
            raise ArithmeticError("A selected site has an invalid AO norm.")
        X[:, i : i + len(a)] = (a / norm[:, None]).T
        norms[i : i + len(a)] = norm
    X.flush()
    del X
    atomic_npz(sites, coords_bohr=coords, norms=norms)
    temp.replace(file)
    return np.load(file, mmap_mode="r")
