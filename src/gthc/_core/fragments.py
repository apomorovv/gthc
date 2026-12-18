"""Use the actual atoms, AO ordering and Gaussian contractions for local charge probes."""

import numpy as np
from pyscf import gto, scf
from pyscf.data import radii
from scipy.sparse.csgraph import connected_components

from . import storage


def groups(mol, maximum=144):
    coords = mol.atom_coords()
    bounds = mol.aoslice_by_atom()[:, 2:]
    widths = np.diff(bounds).ravel()
    radius = radii.COVALENT[[gto.charge(mol.atom_pure_symbol(i)) for i in range(mol.natm)]]
    dist = np.linalg.norm(coords[:, None] - coords, axis=2)
    count, labels = connected_components(dist <= 1.25 * (radius[:, None] + radius), directed=False)

    def divide(ids):
        if len(ids) == 1 or widths[ids].sum() <= maximum:
            return [np.sort(ids)]
        axis = np.argmax(np.ptp(coords[ids], axis=0))
        ordered = ids[np.argsort(coords[ids, axis], kind="stable")]
        cut = np.argmin(abs(np.cumsum(widths[ordered])[:-1] - widths[ids].sum() / 2)) + 1
        return divide(ordered[:cut]) + divide(ordered[cut:])

    return [f for k in range(count) for f in divide(np.flatnonzero(labels == k)) if widths[f].sum()]


def ao_ids(mol, atoms):
    bounds = mol.aoslice_by_atom()[:, 2:]
    return np.concatenate([np.arange(*bounds[i]) for i in atoms])


def fragment_molecule(mol, atoms):
    # Preserve the compiled shells, effective charges, pseudopotential/ECP metadata and AO order.
    frag = mol.copy(deep=False)
    mapping = np.full(mol.natm, -1, dtype=int)
    mapping[atoms] = np.arange(len(atoms))
    frag._atom = [mol._atom[i] for i in atoms]
    frag.atom = frag._atom
    frag.unit = "Bohr"
    frag._atm = np.ascontiguousarray(mol._atm[atoms])
    for attr in ("_bas", "_ecpbas"):
        old = getattr(mol, attr)
        selected = old[mapping[old[:, gto.ATOM_OF]] >= 0].copy()
        selected[:, gto.ATOM_OF] = mapping[selected[:, gto.ATOM_OF]]
        setattr(frag, attr, np.ascontiguousarray(selected))
    frag.charge = 0
    frag.spin = int(frag.atom_charges().sum()) % 2
    frag.symmetry = False
    frag._nelectron = None
    return frag


def blocks(mol, maximum=115):
    groups_ao = [ao_ids(mol, f) for f in groups(mol)]
    return [ids[i : i + maximum] for ids in groups_ao for i in range(0, len(ids), maximum)]


def local_model(mol, atoms, cache):
    f = fragment_molecule(mol, atoms)
    coords = f.atom_coords()
    # Reuse translated copies of the same oriented rigid fragment.
    key = storage.cache_key(
        f._basis,
        f._ecp,
        f.cart,
        [f.atom_symbol(i) for i in range(f.natm)],
        np.round(coords - coords[0], 10).tolist(),
        f.atom_charges().tolist(),
    )
    if key not in cache:
        cache[key] = np.asarray(scf.hf.init_guess_by_minao(f), dtype=float)
    return cache[key]
