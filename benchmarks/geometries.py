"""Water lattice and the closed-shell model orbitals used for the timing experiment."""

import math

import numpy as np
from scipy import linalg

from gthc._core.fragments import ao_ids, groups, local_model


def water(center: tuple[float, float, float], orientation: int = 1):
    """Return an H2O monomer with a 0.9572 A bond and 104.52 degree angle."""
    cx, cy, cz = center
    x = 0.756950327
    z = 0.585882276 * (1 if orientation >= 0 else -1)
    return [
        ("O", (cx, cy, cz)),
        ("H", (cx + x, cy, cz + z)),
        ("H", (cx - x, cy, cz + z)),
    ]


def water_cluster(number_waters: int, spacing: float = 3.0):
    """Build a deterministic, non-periodic water-cluster scaling geometry."""
    number_waters = int(number_waters)
    if number_waters <= 0:
        raise ValueError("number_waters must be positive.")
    side = max(1, math.ceil(number_waters ** (1.0 / 3.0)))
    atoms = []
    for index in range(number_waters):
        ix = index % side
        iy = (index // side) % side
        iz = index // (side * side)
        center = (spacing * ix, spacing * iy, spacing * iz)
        atoms.extend(water(center, orientation=1 if index % 2 == 0 else -1))
    return atoms


def model_occupied(mol):
    """One noniterative full-rank occupied test density for a closed-shell water lattice."""
    overlap = mol.intor_symmetric("int1e_ovlp")
    c = np.zeros((mol.nao, mol.nelectron // 2))
    start = 0
    cache = {}
    for atoms in groups(mol):
        ids = ao_ids(mol, atoms)
        dm = local_model(mol, atoms, cache)
        s = overlap[np.ix_(ids, ids)]
        lower = linalg.cholesky(s, lower=True)
        _, v = linalg.eigh(lower.T @ dm @ lower)
        occ = int(mol.atom_charges()[atoms].sum()) // 2
        c[np.ix_(ids, np.arange(start, start + occ))] = linalg.solve_triangular(
            lower.T, v[:, -occ:]
        )
        start += occ
    if start != c.shape[1]:
        raise ValueError("The water probe requires neutral closed-shell fragments.")
    gram = c.T @ (overlap @ c)
    lock = linalg.cholesky(gram, lower=True)
    c = linalg.solve_triangular(lock, c.T, lower=True).T
    err = np.linalg.norm(c.T @ (overlap @ c) - np.eye(start)) / np.sqrt(start)
    if err > 1e-9:
        raise ArithmeticError(f"Invalid test orbitals: overlap residual {err:.3g}")
    return c, float(err)
