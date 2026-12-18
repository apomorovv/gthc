"""Constrain one fragment's model charge per row, using the existing grid Cholesky."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyscf import lib
from scipy import linalg

from . import block_solve, fragments, products, runtime, storage
from .charge_integrals import RectangularIntegrals
from .worksets import slices


def basis_at(case):
    d = case / "aux"
    meta = storage.read_json(d / "basis.json")
    return products.SelectedMetric(
        storage.array(d / "pairs.npy"),
        storage.array(d / "factor.npy"),
        meta["cholesky"],
        storage.array(d / "scale.npy"),
        meta["key"],
    )


def charge_probes(mol, case, x, groups, signature):
    """Build U independently so G inverse times U can share a sweep over L with Y."""
    dest = case / "fit/charge"
    dest.mkdir(exist_ok=True)
    path = dest / "UT.npy"
    u, done = storage.resumable_matrix(path, (x.shape[1], len(groups)), signature, 1, "F")
    cache = {}
    for n in range(done, len(groups)):
        runtime.check_cancel()
        ids = fragments.ao_ids(mol, groups[n])
        dm = fragments.local_model(mol, groups[n], cache)
        for g in slices(x.shape[1], 2048):
            block = x[ids, g]
            u[g, n] = np.einsum("ig,ig->g", block, dm @ block)
        storage.commit_matrix(path, u, signature, n + 1)
        runtime.progress_update(
            "charge_u", f"Fragment probes {n + 1}/{len(groups)}", n + 1 == len(groups)
        )
    return u


def prepare_shared_solve(mol, case, policy):
    groups = fragments.groups(mol)
    x = storage.array(case / "x/X.npy")
    if 8 * x.shape[1] * len(groups) > policy.host_budget() // 32:
        return None
    aux = basis_at(case)
    signature = storage.cache_key("model-charge-v3", aux.key, [f.tolist() for f in groups])
    charge_probes(mol, case, x, groups, signature)
    return case / "fit/charge/UT.npy"


def fit(mol, case, policy, gpu):
    x, y = storage.array(case / "x/X.npy"), storage.array(case / "fit/Y.npy")
    aux = basis_at(case)
    dest = case / "fit/charge"
    dest.mkdir(exist_ok=True)
    groups = fragments.groups(mol)
    target_file = dest / "targets.npy"
    utfile = dest / "UT.npy"
    signature = storage.cache_key("model-charge-v3", aux.key, [f.tolist() for f in groups])
    u = charge_probes(mol, case, x, groups, signature)
    target, td = storage.resumable_matrix(target_file, (len(groups), aux.rank), signature, 0, "C")
    cache = {}
    with ThreadPoolExecutor(runtime.CPU_THREADS, initializer=lambda: lib.num_threads(1)) as pool:
        ints = RectangularIntegrals(mol, aux, case / "aux", pool)
        # Multiple fragment rows share each pass over the large auxiliary factor.
        batch = min(len(groups), max(1, policy.host_budget() // (64 * (len(aux.pairs) + aux.rank))))
        first = td
        pending = []
        for n in range(first, len(groups)):
            runtime.check_cancel()
            atoms = groups[n]
            ids = fragments.ao_ids(mol, atoms)
            dm = fragments.local_model(mol, atoms, cache)
            ii, jj = np.tril_indices(len(ids))
            raw = np.zeros(len(aux.pairs))
            width = max(1, min(512, policy.host_budget() // (48 * len(raw))))
            for panel in slices(len(ii), width):
                i, j = ii[panel], jj[panel]
                eri = ints.matrix(np.column_stack((ids[i], ids[j])))
                raw += (dm[i, j] * (1 + (i != j))) @ eri
            pending.append(raw)
            if len(pending) == batch or n + 1 == len(groups) or len(pending) >= 16:
                target[first : n + 1] = aux.whiten(np.stack(pending))
                storage.commit_matrix(target_file, target, signature, n + 1)
                pending.clear()
                first = n + 1
            runtime.progress_update(
                "charge", f"Fragment charge {n + 1}/{len(groups)}", n + 1 == len(groups)
            )

    block_solve.solve(x, utfile, case / "lower", dest / "W.npy", policy, gpu)
    w = storage.array(dest / "W.npy")
    gram = u.T @ w
    gram = (gram + gram.T) / 2
    mismatch = np.array(target)
    # Y is column-major, so evaluate constraint residuals in complete column groups.
    for col in slices(y.shape[1], max(1, min(2048, policy.host_budget() // (40 * len(y))))):
        mismatch[:, col] -= u.T @ y[:, col]
    vals, vec = linalg.eigh(gram)
    keep = vals > max(vals[-1] * 1e-12, 0)
    if not np.any(keep):
        raise ArithmeticError("No independent charge probes.")
    coeff = (vec[:, keep] / vals[keep]) @ (vec[:, keep].T @ mismatch)
    yy, done = storage.resumable_matrix(case / "fit/Y_corrected.npy", y.shape, signature, 0, "C")
    width = max(1, min(8192, policy.host_budget() // (48 * y.shape[1])))
    error = -np.array(target)
    for s in slices(len(y), width):
        runtime.check_cancel()
        if s.stop > done:
            start = max(done, s.start)
            panel = slice(start, s.stop)
            np.add(y[panel], w[panel] @ coeff, out=yy[panel])
            storage.commit_matrix(case / "fit/Y_corrected.npy", yy, signature, s.stop)
        # Check rounded output while each block is hot, including any resumed prefix.
        error += u[s].T @ yy[s]
        runtime.progress_update(
            "charge_rows", f"Corrected Y rows {s.stop:,}/{len(y):,}", s.stop == len(y)
        )
    norm = max(np.linalg.norm(target), 1e-30)
    err = float(np.linalg.norm(error) / norm)
    if not np.isfinite(err) or err > 1e-7:
        raise ArithmeticError(f"Fragment charge residual {err:.3e}")
    return dict(
        probes=len(groups),
        independent=int(keep.sum()),
        relative_before=float(np.linalg.norm(mismatch) / norm),
        relative_after=err,
        factor_bytes=yy.nbytes,
    )
