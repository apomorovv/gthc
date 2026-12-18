"""Compact THC factors and contractions in the input molecule's AO order."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class THCFactors:
    """A real, fragment-constrained THC fit with signed molecular response terms.

    X has shape (N, R), Y has shape (R, k) and Z = Y @ Y.T has shape (R, R).
    A and B have shape (channels, N, N). They are the removed and added
    potentials, respectively. Use eri() or get_jk() for the full interaction.
    """

    X: Matrix = field(repr=False)
    Y: Matrix = field(repr=False)
    A: Matrix = field(repr=False)
    B: Matrix = field(repr=False)
    workdir: Path | None = None

    def __post_init__(self):
        if self.X.ndim != 2 or self.Y.ndim != 2 or self.X.shape[1] != self.Y.shape[0]:
            raise ValueError("Expected X[N,R] and Y[R,k] with a common site dimension.")
        n = self.X.shape[0]
        if self.A.ndim != 3 or self.A.shape != self.B.shape or self.A.shape[1:] != (n, n):
            raise ValueError("Expected matching A and B arrays of shape (channels, N, N).")
        for array in (self.X, self.Y, self.A, self.B):
            if array.dtype != np.float64:
                raise ValueError("Factors must be float64.")
            array.flags.writeable = False

    def __repr__(self):
        return f"THCFactors(X={self.X.shape}, Y={self.Y.shape}, channels={len(self.A)})"

    @cached_property
    def Z(self) -> Matrix:
        """Materialize and cache the R × R grid interaction (8 R² bytes)."""
        z = self.Y @ self.Y.T
        z.flags.writeable = False
        return z

    def eri(self, i: int, j: int, k: int, ell: int) -> float:
        """Return one corrected (ij|kl) in chemists' notation, in Hartree."""
        i, j, k, ell = map(operator.index, (i, j, k, ell))
        if min(i, j, k, ell) < 0 or max(i, j, k, ell) >= self.X.shape[0]:
            raise IndexError("AO index out of range.")
        left = (self.X[i] * self.X[j]) @ self.Y
        right = (self.X[k] * self.X[ell]) @ self.Y
        removed = self.A[:, i, j] @ self.A[:, k, ell]
        added = self.B[:, i, j] @ self.B[:, k, ell]
        return float(left @ right - removed + added)

    def get_jk(
        self, dm: Matrix, *, block_size: int = 512, with_k: bool = True
    ) -> tuple[Matrix, Matrix | None]:
        """Contract a real symmetric AO density with the corrected interaction.

        Uses PySCF's J and K convention (no implicit occupancy factor).
        Only one block of Z is needed at a time. With an RHF density 2 C C.T
        the two-electron part of the Fock matrix is J - K/2. Set with_k=False
        to skip exchange and return (J, None).
        """
        dm = np.asarray(dm)
        n, r = self.X.shape
        if dm.shape != (n, n) or np.iscomplexobj(dm) or not np.isfinite(dm).all():
            raise ValueError("Expected a finite real AO density of shape (N, N).")
        if not np.allclose(dm, dm.T, rtol=1e-10, atol=1e-12):
            raise ValueError("The AO density must be symmetric.")
        if not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer.")

        x, y = self.X, self.Y
        blocks = [slice(i, min(i + block_size, r)) for i in range(0, r, block_size)]
        rho = np.empty(r)
        for s in blocks:
            rho[s] = np.einsum("ig,ig->g", x[:, s], dm @ x[:, s])
        potential = y @ (y.T @ rho)
        j = np.zeros((n, n))
        k = np.zeros_like(j) if with_k else None
        for index, s in enumerate(blocks):
            xs = x[:, s]
            j += (xs * potential[s]) @ xs.T
            if not with_k:
                continue
            row = xs.T @ dm
            mid = np.zeros_like(row)
            # The other triangular half is the transpose. Double off-diagonal
            # contributions before symmetrizing the final AO matrix.
            for t in blocks[index:]:
                z = y[s] @ y[t].T
                weight = 1 if s == t else 2
                mid += weight * ((z * (row @ x[:, t])) @ x[:, t].T)
            k += xs @ mid

        for sign, matrices in ((-1, self.A), (1, self.B)):
            for m in matrices:
                j += sign * np.vdot(m, dm) * m
                if with_k:
                    k += sign * (m @ dm @ m.T)
        return (j + j.T) / 2, (k + k.T) / 2 if with_k else None

    def save(self, filename: str | Path) -> None:
        """Save X, Y, A and B as an uncompressed NumPy archive. Z is derivable."""
        with Path(filename).open("wb") as stream:
            np.savez(stream, X=self.X, Y=self.Y, A=self.A, B=self.B)

    @classmethod
    def load(cls, filename: str | Path) -> THCFactors:
        """Read a portable archive produced by save()."""
        with np.load(filename, allow_pickle=False) as data:
            return cls(data["X"], data["Y"], data["A"], data["B"])
