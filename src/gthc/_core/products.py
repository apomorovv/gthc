"""Screen Gaussian pairs, select regional Coulomb pivots and whiten their metric."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyscf import lib
from scipy import linalg
from threadpoolctl import threadpool_limits

from . import runtime
from .integrals import configure_integrals, exact_selected_matrix
from .runtime import (
    SEED,
    NumericalConvergenceError,
    check_cancel,
    host_available_bytes,
    live_stage,
    progress_update,
    say,
)
from .storage import array_digest, atomic_json, atomic_npy, disk_array, read_json


def physical_candidates(mol, decay_cutoff):
    """Screen shell pairs by their Gaussian product attenuation in Bohr."""
    loc = mol.ao_loc_nr()
    shell_atoms = np.array([mol.bas_atom(i) for i in range(mol.nbas)])
    centers = mol.atom_coords()[shell_atoms]
    exponents = np.array([mol.bas_exp(i).min() for i in range(mol.nbas)])
    decay_limit = -math.log(decay_cutoff)

    def screen_shell(i):
        delta = centers[: i + 1] - centers[i]
        decay = exponents[i] * exponents[: i + 1] / (exponents[i] + exponents[: i + 1])
        decay *= np.einsum("ij,ij->i", delta, delta)
        pairs, diagonal, regions = [], [], []
        for j in np.flatnonzero(decay <= decay_limit):
            a, b = np.indices((loc[i + 1] - loc[i], loc[j + 1] - loc[j]))
            a, b = a.ravel(), b.ravel()
            if i == j:
                keep = a >= b
                a, b = a[keep], b[keep]
            self_integrals = mol.intor_by_shell("int2e", (i, int(j), i, int(j)))
            diagonals = self_integrals[a, b, a, b]
            owner = shell_atoms[i] if exponents[i] > exponents[j] else shell_atoms[j]
            pairs.append(np.column_stack((a + loc[i], b + loc[j])))
            diagonal.append(diagonals)
            regions.append(np.full(len(a), owner, dtype=int))
        return tuple(np.concatenate(parts) for parts in (pairs, diagonal, regions))

    with ThreadPoolExecutor(
        max_workers=min(runtime.CPU_THREADS, mol.nbas), initializer=lambda: lib.num_threads(1)
    ) as pool:
        blocks = []
        for i, block in enumerate(pool.map(screen_shell, range(mol.nbas)), 1):
            check_cancel()
            blocks.append(block)
            progress_update(
                "physical_screen",
                f"Physical screening AO shells={i}/{mol.nbas}",
                force=i == mol.nbas,
            )
    pairs, diagonal, regions = (np.concatenate(parts) for parts in zip(*blocks))
    usable = diagonal > max(float(diagonal.max()) * 1e-14, 1e-300)
    return pairs[usable], diagonal[usable], regions[usable]


def atomic_coefficients(mol):
    """Block diagonal free-atom occupied orbitals in the molecular AO basis."""
    from pyscf.scf import atom_hf

    with lib.with_omp_threads(min(4, runtime.CPU_THREADS)):
        atomic = atom_hf.get_atm_nrhf(mol)
    slices = mol.aoslice_by_atom()
    sph_slices = mol.aoslice_by_atom(ao_loc=mol.ao_loc_nr(cart=False))
    to_cart = mol.cart2sph_coeff() if mol.cart else None
    local = []
    for atom, (_, _, first, last) in enumerate(slices):
        _, _, coeff, occ = atomic[mol.atom_symbol(atom)]
        occupied = occ > 0
        values = coeff[:, occupied] * np.sqrt(occ[occupied])
        if to_cart is not None:
            _, _, a, b = sph_slices[atom]
            values = to_cart[first:last, a:b] @ values
        local.append(values)
    return slices[:, 2:], local


def selection_regions(mol, max_aos):
    """Group bonded atoms, then split oversized components along a spatial axis."""
    from pyscf.data import radii
    from scipy.sparse.csgraph import connected_components

    coords = mol.atom_coords()
    count = np.diff(mol.aoslice_by_atom()[:, 2:], axis=1).ravel()
    r = radii.COVALENT[mol.atom_charges()]
    delta = coords[:, None] - coords
    distance2 = np.einsum("ijk,ijk->ij", delta, delta)
    bonds = distance2 <= (1.25 * (r[:, None] + r)) ** 2

    def partition(ids):
        if len(ids) == 1 or count[ids].sum() <= max_aos:
            return [ids]
        axis = np.argmax(np.ptp(coords[ids], axis=0))
        ids = ids[np.argsort(coords[ids, axis], kind="stable")]
        sizes = np.cumsum(count[ids])[:-1]
        split = int(np.argmin(abs(sizes - count[ids].sum() / 2))) + 1
        return partition(ids[:split]) + partition(ids[split:])

    if count.sum() <= max_aos:
        return [np.arange(len(count))]
    components, labels = connected_components(bonds, directed=False)
    return [
        part for label in range(components) for part in partition(np.flatnonzero(labels == label))
    ]


def local_atomic_probes(pairs, atom_slices, occupations, seed, nprobes):
    """Pack random AO × atomic-occupied products and exact atomic charge probes."""
    i, j = pairs.T
    aos, inverse = np.unique(pairs, return_inverse=True)
    mu, nu = inverse.reshape(-1, 2).T
    rng = np.random.default_rng(seed)
    occupied = np.zeros((len(aos), nprobes))
    charges = []
    for (first, last), C in zip(atom_slices, occupations, strict=True):
        if not C.shape[1]:
            continue
        loc = np.flatnonzero((first <= aos) & (aos < last))
        if not len(loc):
            continue
        occupied[loc] = C[aos[loc] - first] @ rng.standard_normal((C.shape[1], nprobes))
        take = np.flatnonzero((i >= first) & (i < last) & (j >= first) & (j < last))
        if len(take):
            charge = np.zeros(len(pairs))
            charge[take] = np.einsum("ij,ij->i", C[i[take] - first], C[j[take] - first])
            charge[take] *= np.where(i[take] == j[take], 1.0, 2.0)
            charges.append(charge)
    xi = rng.standard_normal(occupied.shape) / np.sqrt(nprobes)
    exchange = (xi[mu] * occupied[nu] + xi[nu] * occupied[mu]) / np.where(i == j, 2, 1)[:, None]
    return np.vstack((exchange.T, *charges))


def shortlist_products(pairs, diagonal, owners, group, atom_group, importance, quota, limit):
    i, j = pairs.T
    entries = np.flatnonzero(owners == group)
    if len(entries) <= limit:
        return entries
    scores = np.sqrt(diagonal) * (0.05 + np.sqrt(importance[i] + importance[j]))
    order = entries[np.argsort(-scores[entries], kind="stable")]
    inside = (atom_group[i[order]] == group) & (atom_group[j[order]] == group)
    # Keep representative inter-region products and enough local alternatives.
    outside_budget = min(2 * quota, limit // 4)
    nearby = order[~inside][:outside_budget]
    local = order[inside][: limit - len(nearby)]
    chosen = np.r_[local, nearby]
    if len(chosen) < limit:
        chosen = np.r_[chosen, order[~np.isin(order, chosen)][: limit - len(chosen)]]
    return chosen


def residual_pivots(metric, probes, limit, residual_weight):
    """Greedy reduction of residual Coulomb error in the probe densities."""
    diag = metric.diagonal().copy()
    floor = max(diag.max() * 1e-11, 1e-300)
    L = np.zeros((limit, len(diag)))
    targets = np.asfortranarray(probes @ metric)
    chosen = []
    for step in range(limit):
        check_cancel()
        available = diag > floor
        if not np.any(available):
            break
        gain = np.einsum("ij,ij->j", targets, targets) / np.maximum(diag, floor)
        score = np.where(available, gain + residual_weight * diag, -np.inf)
        pivot = int(np.argmax(score))
        norm = np.sqrt(diag[pivot])
        col = (metric[pivot] - L[:step, pivot] @ L[:step]) / norm
        col[pivot] = norm
        L[step] = col
        update = targets[:, pivot].copy() / norm
        targets = linalg.blas.dger(-1.0, update, col, a=targets, overwrite_a=1)
        diag -= col * col
        diag[pivot] = 0.0
        chosen.append(pivot)
    return np.asarray(chosen, dtype=int)


def factor_auxiliary_metric(metric, cutoff):
    """Normalize Coulomb norms and remove numerically dependent directions."""
    scale = np.sqrt(metric.diagonal())
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise NumericalConvergenceError("The Coulomb metric has invalid self-interactions")
    metric /= scale[:, None]
    metric /= scale[None, :]
    # Cholesky is fast for a well-conditioned set. dpocon estimates the reciprocal 1-norm condition.
    norm1 = linalg.lapack.dlange("1", metric)
    lower, info = linalg.lapack.dpotrf(metric, lower=1)
    if info == 0:
        rcond, status = linalg.lapack.dpocon(lower, norm1, uplo="L")
        if status == 0 and rcond >= cutoff:
            lower *= scale[:, None]
            return (
                lower,
                None,
                dict(aux_factor="cholesky", aux_reciprocal_condition=rcond),
            )
    del lower
    values, vectors = linalg.eigh(
        metric, lower=True, overwrite_a=True, driver="evr", check_finite=False
    )
    if values[-1] <= 0 or values[0] < -1e-8 * values[-1]:
        raise NumericalConvergenceError("The Coulomb metric is not positive semidefinite")
    first = int(np.searchsorted(values, cutoff * values[-1], side="right"))
    transform = vectors[:, first:]
    transform /= np.sqrt(values[first:])[None, :]
    transform /= scale[:, None]
    return (
        None,
        transform,
        dict(
            aux_factor="eigen",
            aux_reciprocal_condition=float(values[first] / values[-1]),
        ),
    )


@dataclass(frozen=True)
class SelectedMetric:
    pairs: np.ndarray
    factor: np.ndarray
    cholesky: bool
    scale: np.ndarray
    key: str

    @property
    def rank(self):
        return self.factor.shape[1]

    def whiten(self, raw):
        if self.cholesky:
            return linalg.solve_triangular(self.factor, raw.T, lower=True, check_finite=False).T
        return raw @ self.factor


def store_selected_metric(mol, pairs, folder, cfg):
    """Factor the Coulomb metric for these ordered, already selected AO pairs."""
    meta = folder / "basis.json"
    import tempfile

    from .aux_workspace import factor as mapped_factor

    available = int(cfg.cpu_memory_fraction * host_available_bytes())
    mapped = 3 * 8 * len(pairs) ** 2 > available
    with tempfile.TemporaryDirectory(dir=folder, prefix="metric_workspace_") as temporary:
        with live_stage(f"Assemble and whiten the metric of {len(pairs):,} selected products"):
            if mapped:
                workspace = Path(temporary)
                matrix = disk_array(
                    workspace / "correlation.npy", (len(pairs), len(pairs)), order="F"
                )
                exact_selected_matrix(mol, pairs, matrix)
                lower, transform, scale, kind = mapped_factor(
                    matrix, cfg.product_metric_rcond, workspace, available
                )
                say(f"Selected Coulomb factor: {kind}")
            else:
                matrix = exact_selected_matrix(mol, pairs)
                scale = np.sqrt(matrix.diagonal())
                lower, transform, _ = factor_auxiliary_metric(matrix, cfg.product_metric_rcond)
            factor = lower if lower is not None else transform
            key = array_digest(pairs, factor)
            for name, value in (("pairs", pairs), ("factor", factor), ("scale", scale)):
                atomic_npy(folder / f"{name}.npy", value)
            is_cholesky = lower is not None
            rank = factor.shape[1]
            del value, factor, lower, transform, matrix
    atomic_json(meta, dict(key=key, cholesky=is_cholesky, rank=rank))
    say(f"{len(pairs):,} products, {rank:,} independent Coulomb directions")
    return SelectedMetric(
        pairs, np.load(folder / "factor.npy", mmap_mode="r"), is_cholesky, scale, key
    )


def select_products(mol, ratio, folder, cfg, policy):
    meta = folder / "basis.json"
    if meta.is_file() and (folder / "pairs.npy").is_file():
        info = read_json(meta)
        pairs = np.load(folder / "pairs.npy", allow_pickle=False)
        valid_pairs = (
            pairs.ndim == 2
            and pairs.shape[1] == 2
            and len(pairs) > 0
            and np.issubdtype(pairs.dtype, np.integer)
            and pairs.min() >= 0
            and pairs.max() < mol.nao
        )
        if valid_pairs:
            configure_integrals(folder)
            try:
                factor = np.load(folder / "factor.npy", mmap_mode="r", allow_pickle=False)
                scale = np.load(folder / "scale.npy", allow_pickle=False)
                if (
                    factor.shape == (len(pairs), info["rank"])
                    and scale.shape == (len(pairs),)
                    and factor.dtype == np.float64
                    and scale.dtype == np.float64
                ):
                    say(
                        f"Reuse {len(pairs):,} selected products with Coulomb rank {factor.shape[1]:,}"
                    )
                    return SelectedMetric(pairs, factor, info["cholesky"], scale, info["key"])
            except (OSError, EOFError, ValueError, KeyError):
                pass
            say("Rebuild the missing Coulomb metric from the saved product list.")
            return store_selected_metric(mol, pairs, folder, cfg)
    with live_stage("Screen Gaussian shell pairs and compute Coulomb norms"):
        pool, diag, homes = physical_candidates(mol, cfg.product_decay_cutoff)
    configure_integrals(folder)
    slices, occupied = atomic_coefficients(mol)
    # Squared overlaps with occupied free-atom orbitals guide the regional shortlist.
    S = mol.intor_symmetric("int1e_ovlp")
    importance = np.concatenate(
        [np.sum((S[a:b, a:b] @ c) ** 2, axis=1) for (a, b), c in zip(slices, occupied, strict=True)]
    )
    regions = selection_regions(mol, cfg.product_region_aos)
    labels = np.empty(mol.natm, dtype=int)
    for g, atoms in enumerate(regions):
        labels[atoms] = g
    owners = labels[homes]
    ao_region = np.repeat(labels, slices[:, 1] - slices[:, 0])
    blocks = []
    for g, atoms in enumerate(regions):
        nlocal = int((slices[atoms, 1] - slices[atoms, 0]).sum())
        region_path = folder / f"region_{g:04d}.npy"
        if region_path.exists():
            blocks.append(np.load(region_path, allow_pickle=False))
            continue
        cap, keep = math.ceil(2.5 * nlocal), math.ceil(ratio * nlocal)
        ids = shortlist_products(
            pool,
            diag,
            owners,
            g,
            ao_region,
            importance,
            cap,
            max(keep, math.ceil(cfg.product_candidate_factor * cap)),
        )
        if len(ids) == 0:
            continue
        candidates = pool[ids]
        with live_stage(f"Region {g + 1}/{len(regions)} with {len(ids)} candidate products"):
            metric = exact_selected_matrix(mol, candidates)
            probes = local_atomic_probes(
                candidates, slices, occupied, SEED + g, cfg.product_selection_probes
            )
            with threadpool_limits(limits=min(4, runtime.CPU_THREADS), user_api="blas"):
                chosen = residual_pivots(metric, probes, min(keep, len(ids)), cfg.residual_weight)
            block = candidates[chosen]
            atomic_npy(region_path, block)
            blocks.append(block)
            del metric
    if not blocks or not any(map(len, blocks)):
        raise ArithmeticError("No Coulomb products survived selection.")
    pairs = np.concatenate(blocks)
    shells = np.searchsorted(mol.ao_loc_nr()[1:], pairs, side="right")
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0], shells[:, 1], shells[:, 0]))]
    return store_selected_metric(mol, pairs, folder, cfg)
