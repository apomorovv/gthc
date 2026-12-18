"""Density-independent interpolation of one or more molecular charge directions."""

import numpy as np
from scipy import linalg

from . import runtime, storage
from .worksets import slices

LABELS = ("pure", "one_atomic", "two_atomic")


def atomic_terms(mol, radial):
    """Return shell, AO within shell, AO, and population for the model D0."""
    z = mol.atom_charges().astype(float)
    if z.sum() <= 0 or mol.nelectron <= 0:
        raise ValueError("A positive molecular model charge is required.")
    loc = mol.ao_loc_nr()
    terms = []
    for atom, electrons in enumerate(mol.nelectron * z / z.sum()):
        if electrons <= 0:
            continue
        lo, hi = mol.aoslice_by_atom()[atom, :2]
        if lo == hi:
            raise ValueError(f"Atom {atom + 1} carries model charge but has no AO basis.")
        # Ordinary molecular bases use an s contraction. For a shell-only custom
        # basis distribute the population evenly over its lowest angular multiplet.
        ell = min(mol.bas_angular(s) for s in range(lo, hi))
        choices = []
        with mol.with_common_orig(mol.atom_coord(atom)):
            for sh in range(lo, hi):
                if mol.bas_angular(sh) != ell:
                    continue
                part = (sh, sh + 1, sh, sh + 1)
                norms = mol.intor("int1e_ovlp", shls_slice=part).diagonal().copy()
                r2 = mol.intor("int1e_r2", shls_slice=part).diagonal()
                width = len(norms) // mol.bas_nctr(sh)
                for start in range(0, len(norms), width):
                    ids = np.arange(start, start + width)
                    radius = float(np.sqrt(np.mean(r2[ids] / norms[ids])))
                    choices.append((abs(radius - 1.5), sh, ids, norms))
        if radial >= len(choices):
            raise ValueError(
                f"Atom {atom + 1} has insufficient radial contractions for two atomic channels."
            )
        _, sh, ids, norms = sorted(choices, key=lambda c: c[0])[radial]
        for a in ids:
            terms.append((int(sh), int(a), int(loc[sh] + a), electrons / (len(ids) * norms[a])))
    return terms


def atomic_coulomb(mol, terms, partial):
    """Evaluate a single copy of each symmetric bra pair where the allocation permits."""
    from pyscf import lib

    n = mol.nao
    loc = mol.ao_loc_nr()
    words = n * (n + 1) // 2
    max_shell = max(int(loc[sh + 1] - loc[sh]) for sh, _, _, _ in terms)
    packed = (
        words * max_shell**2 <= 2**31 - 1
        and 8 * words * (4 + max_shell**2) < runtime.RESOURCE_POLICY.host_budget()
    )
    done = 0
    j = None
    if partial.is_file():
        with np.load(partial, allow_pickle=False) as old:
            done = int(old["done"])
            j = old["j"]
        if j.shape not in ((n, n), (words,)) or done < 0 or done > len(terms):
            raise ValueError("Invalid atomic Coulomb checkpoint")
        if packed and j.ndim == 2:
            j = lib.pack_tril((j + j.T) * 0.5)
        elif not packed and j.ndim == 1:
            j = lib.unpack_tril(j)
    if packed:
        if j is None:
            j = np.zeros(words)
        runtime.say(f"Analytical model charge | {words:,} unique bra pairs per atomic direction")
        for k in range(done, len(terms)):
            runtime.check_cancel()
            sh, a, _, pop = terms[k]
            eri = mol.intor(
                "int2e", aosym="s2ij", shls_slice=(0, mol.nbas, 0, mol.nbas, sh, sh + 1, sh, sh + 1)
            )
            j = linalg.blas.daxpy(eri[:, a, a], j, a=pop)
            del eri
            if (k + 1) % 8 == 0 or k + 1 == len(terms):
                storage.atomic_npz(partial, done=k + 1, j=j)
            runtime.progress_update(
                "atomic_eri", f"Analytical model charge {k + 1}/{len(terms)}", k + 1 == len(terms)
            )
        return lib.unpack_tril(j)
    if j is None:
        j = np.zeros((n, n))
    # Use bounded bra shell panels, also for large generally contracted shells.
    loc = mol.ao_loc_nr()
    for k in range(done, len(terms)):
        runtime.check_cancel()
        sh, a, _, pop = terms[k]
        width = loc[sh + 1] - loc[sh]
        max_rows = max(1, min(mol.nao, int(64 * 2**20) // (8 * mol.nao * width**2)))
        i = 0
        while i < mol.nbas:
            stop = min(
                mol.nbas,
                max(
                    i + 1,
                    int(np.searchsorted(loc, loc[i] + max_rows, side="right") - 1),
                ),
            )
            eri = mol.intor(
                "int2e",
                aosym="s1",
                shls_slice=(i, stop, 0, mol.nbas, sh, sh + 1, sh, sh + 1),
            )
            j[loc[i] : loc[stop]] += pop * eri[:, :, a, a]
            i = stop
        if (k + 1) % 8 == 0 or k + 1 == len(terms):
            storage.atomic_npz(partial, done=k + 1, j=j)
            runtime.say(f"Analytical model charge: {k + 1}/{len(terms)} atomic AO columns")
    return (j + j.T) * 0.5


def add_charge(acc, x, v):
    return acc + (x * v) @ x.T


def fitted_coulomb(x, v, gpu):
    """Parallelize independent site sums and reduce the AO matrices once."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from .worksets import Engine, select_engines

    n, r = x.shape
    w = min(r, 2048)
    engines = [Engine()]
    if gpu is not None:
        pilot = np.ascontiguousarray(x[: min(n, 1024), : min(w, 1024)])
        selected, _ = select_engines(
            gpu, runtime.RESOURCE_POLICY, pilot, pilot.T, share_cpu=r >= 4 * w
        )
        engines = [
            e for e in selected if e.device is None or 8 * (3 * n * n + 5 * n * w) < e.space
        ] or [Engine()]
    cap = max(1, runtime.RESOURCE_POLICY.host_budget() // (8 * (3 * n * n + 5 * n * w)))
    engines = engines[: min(cap, (r + w - 1) // w)]
    work = iter(slices(r, w))
    lock = threading.Lock()

    def consume(e):
        acc = np.zeros((n, n), order="F") if e.device is None else e.zeros((n, n))
        while True:
            with lock:
                sl = next(work, None)
            if sl is None:
                break
            runtime.check_cancel()
            xx = x[:, sl]
            if e.device is None:
                weighted = np.asfortranarray(xx * v[sl])
                acc = linalg.blas.dgemm(
                    1.0, weighted, xx, beta=1.0, c=acc, trans_b=1, overwrite_c=1
                )
            else:
                acc = e.run(add_charge, acc, e.put(xx), e.put(v[sl]), donate=(0,))
                e.ready(acc)
            runtime.progress_update(
                "atomic_fit", f"Fit model charge through site {sl.stop:,}/{r:,}"
            )
        return e.host(acc)

    if len(engines) == 1:
        return consume(engines[0])
    with ThreadPoolExecutor(max_workers=len(engines)) as pool:
        values = pool.map(consume, engines)
        fitted = np.array(next(values), copy=True)
        for part in values:
            fitted += part
    return fitted


def model_potentials(mol, case, x, y, radial, gpu=None):
    folder = case / "atomic_model"
    terms = atomic_terms(mol, radial)
    j = atomic_coulomb(mol, terms, folder / f"exact_{radial}_partial.npz")
    ids = np.array([t[2] for t in terms])
    pop = np.array([t[3] for t in terms])
    rho = np.empty(x.shape[1])
    for s in slices(len(rho), 1024):
        block = x[ids, s]
        rho[s] = np.einsum("ig,i,ig->g", block, pop, block)
    v = y @ (y.T @ rho)
    fitted = fitted_coulomb(x, v, gpu)
    diagonal = np.zeros(mol.nao)
    np.add.at(diagonal, ids, pop)
    return diagonal, (fitted + fitted.T) * 0.5, j


def normalize(diagonals, potentials):
    """Whiten the charge potentials using their small Coulomb Gram matrix."""
    gram = diagonals @ potentials.diagonal(axis1=1, axis2=2).T
    scale = np.sqrt(np.diag(gram))
    if not np.isfinite(scale).all() or np.min(scale) <= 0:
        raise ArithmeticError("Invalid molecular Coulomb norm.")
    unit = gram / scale[:, None] / scale
    if np.max(abs(unit - unit.T)) > 1e-8:
        raise ArithmeticError("The molecular charge potentials violate Coulomb reciprocity.")
    eig, vec = linalg.eigh((unit + unit.T) * 0.5)
    if eig[0] <= eig[-1] * 1e-10:
        raise ValueError("The requested charge directions are linearly dependent.")
    transform = (vec / np.sqrt(eig)).T / scale[None, :]
    return (transform @ potentials.reshape(len(gram), -1)).reshape(potentials.shape)


def channels(mol, case, x, y, count=1, gpu=None):
    if count not in (0, 1, 2):
        raise ValueError("Use zero, one or two atomic charge directions.")
    folder = case / "atomic_model"
    folder.mkdir(exist_ok=True)
    dest = folder / "channels.npz"
    shape = (count, mol.nao, mol.nao)
    with storage.cache_writer(folder):
        if dest.is_file():
            with np.load(dest, allow_pickle=False) as z:
                a, b = z["removed"], z["added"]
                if a.shape == b.shape == shape and np.isfinite(z["relative_residual"]):
                    return a, b
        residual = 0.0
        if count:
            d, old, new = [
                np.stack(seq)
                for seq in zip(*(model_potentials(mol, case, x, y, i, gpu) for i in range(count)))
            ]
            if count == 2:
                for m in (d, old, new):
                    m[1] = 0.7 * m[0] + 0.3 * m[1]
            a, b = normalize(d, old), normalize(d, new)
            for i, diag in enumerate(d):
                added = np.tensordot(b.diagonal(axis1=1, axis2=2) @ diag, b, axes=1)
                removed = np.tensordot(a.diagonal(axis1=1, axis2=2) @ diag, a, axes=1)
                rel = np.linalg.norm(old[i] + added - removed - new[i]) / max(
                    np.linalg.norm(new[i]), 1e-300
                )
                residual = max(residual, float(rel))
            if not np.isfinite(residual) or residual > 1e-9:
                raise ArithmeticError(f"Atomic channel interpolation failed: {residual:.3g}")
        else:
            a, b = np.empty(shape), np.empty(shape)
        storage.atomic_npz(dest, removed=a, added=b, count=count, relative_residual=residual)
        for i in range(count):
            (folder / f"exact_{i}_partial.npz").unlink(missing_ok=True)
        return a, b


def load_channels(case):
    with np.load(case / "atomic_model/channels.npz", allow_pickle=False) as z:
        return z["removed"], z["added"]
