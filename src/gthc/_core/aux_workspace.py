"""In-place LAPACK fallback for the selected-product Coulomb metric under RAM pressure."""

import numpy as np
from scipy import linalg

from . import runtime, storage
from .worksets import slices


def factor(metric, cutoff, directory, available):
    """Use the original correlation scaling, 1-norm condition test and eigenvalue cutoff."""
    n = len(metric)
    scale = np.sqrt(metric.diagonal())
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise runtime.NumericalConvergenceError("Invalid Coulomb self-interactions.")
    width = max(1, min(n, available // (40 * n)))
    norm1 = 0.0
    for s in slices(n, width):
        runtime.check_cancel()
        panel = metric[:, s]
        panel /= scale[:, None]
        panel /= scale[s][None, :]
        norm1 = max(norm1, float(np.abs(panel).sum(axis=0).max()))
    # POTRF destroys its input on failure. Preserve the correlation matrix for the eigen fallback.
    work = storage.disk_array(directory / "trial_cholesky.npy", (n, n), order="F")
    for s in slices(n, width):
        work[:, s] = metric[:, s]
    lower, info = linalg.lapack.dpotrf(work, lower=1, overwrite_a=1, clean=0)
    if info < 0:
        raise ArithmeticError(f"Selected-metric POTRF argument {-info} is invalid.")
    if info == 0:
        rcond, status = linalg.lapack.dpocon(lower, norm1, uplo="L")
        if status == 0 and rcond >= cutoff:
            for s in slices(n, width):
                lower[:, s] *= scale[:, None]
                for j in range(s.start, s.stop):
                    lower[:j, j] = 0.0
            return lower, None, scale, "mapped Cholesky"
    del lower, work
    (directory / "trial_cholesky.npy").unlink()
    # SYEV stores eigenvectors in the original Fortran-contiguous mapped matrix.
    # Its extra LAPACK work is linear in n for a fixed LAPACK block size.
    size, status = linalg.lapack.dsyev_lwork(n, lower=1)
    if status:
        raise ArithmeticError(f"LAPACK SYEV workspace query returned {status}")
    values, vectors, info = linalg.lapack.dsyev(
        metric, compute_v=1, lower=1, lwork=int(size), overwrite_a=1
    )
    if info or values[-1] <= 0 or values[0] < -1e-8 * values[-1]:
        raise runtime.NumericalConvergenceError(f"Invalid selected Coulomb eigensystem ({info}).")
    first = int(np.searchsorted(values, cutoff * values[-1], side="right"))
    transform = vectors[:, first:]
    for s in slices(n - first, width):
        runtime.check_cancel()
        transform[:, s] /= np.sqrt(values[first + s.start : first + s.stop])[None, :]
        transform[:, s] /= scale[:, None]
    return None, transform, scale, "mapped LAPACK SYEV"
