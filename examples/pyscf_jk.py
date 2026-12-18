"""Use an existing PySCF molecule, compare J/K, and save all response terms."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import gto, scf

from gthc import THCFactors, build_thc

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
factors = build_thc(mol, execution="cpu", threads=2)

# One common density for both calculations, without running SCF.
dm = scf.hf.init_guess_by_minao(mol)
j, k = factors.get_jk(dm)
j0, k0 = scf.hf.get_jk(mol, dm)
for label, actual, reference in [("J", j, j0), ("K", k, k0)]:
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    print(f"Relative {label} error {error:.3e}")

with TemporaryDirectory() as folder:
    path = Path(folder) / "h2.npz"
    factors.save(path)
    restored = THCFactors.load(path)
    np.testing.assert_allclose(restored.get_jk(dm), (j, k))
