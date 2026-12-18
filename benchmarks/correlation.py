"""Doubles correlation energies at common orbitals, including signed response terms."""

import math

import numpy as np
from pyscf import df, lib, mp
from threadpoolctl import threadpool_limits

from gthc._core.runtime import GIB, TileDevice, check_cancel, progress_update, say
from gthc._core.storage import (
    array_digest,
    cache_key,
    cache_writer,
    commit_matrix,
    resumable_matrix,
)

POST_REV = "gthc-doubles-v1"


def project_transitions(v, o, y):
    return (v * o) @ y


def transition_factors(mf, nocc, folder, X, fit, identity, policy, gpu):
    occupied, virtual = mf.mo_coeff[:, :nocc].T @ X, mf.mo_coeff[:, nocc:].T @ X
    nv, sites = virtual.shape
    rank = fit.shape[1]
    path = folder / "transition_factors.npy"
    signature = cache_key(POST_REV, identity, array_digest(mf.mo_coeff))
    tile = policy.tile(nv + rank, arrays=4, maximum=8192)
    dispatch = TileDevice(gpu, "auto")
    with cache_writer(folder):
        factors, done = resumable_matrix(path, (nocc, nv, rank), signature, axis=0, order="C")
        say(
            f"Transition factors: {nocc} × {nv} × {rank}, {factors.nbytes / GIB:.3f} GiB on disk; {done}/{nocc} occupied rows complete."
        )
        for i in range(done, nocc):
            row = np.zeros((nv, rank))
            for start in range(0, sites, tile):
                g = slice(start, start + tile)
                v, o, y = virtual[:, g], occupied[i, g], fit[g]
                row += dispatch.run(
                    "MO transition projection",
                    lambda: project_transitions(v, o, y),
                    (
                        (
                            lambda: gpu.host(
                                gpu.call(
                                    "MO transition projection",
                                    project_transitions,
                                    gpu.array(v),
                                    gpu.array(o),
                                    gpu.array(y),
                                )
                            )
                        )
                        if gpu
                        else None
                    ),
                )
            factors[i] = row
            commit_matrix(path, factors, signature, i + 1)
            progress_update(
                "post_ov", f"Transformed occupied rows {i + 1}/{nocc}", force=i + 1 == nocc
            )
    return factors


def pair_from_integrals(eri, gaps_i, gaps_j, xp):
    denominator = gaps_i[:, None] + gaps_j[None, :]
    os = -xp.sum(eri * eri / denominator)
    ss = -0.5 * xp.sum((eri - eri.T) ** 2 / denominator)
    return xp.stack((os, ss))


def corrected_pair(bi, bj, gi, gj, pi, pj, mi, mj, xp):
    eri = bi @ bj.T
    if pi is not None:
        eri = eri + pi @ pj.T - mi @ mj.T
    return pair_from_integrals(eri, gi, gj, xp)


def corrected_pair_device(bi, bj, gi, gj, pi, pj, mi, mj):
    import jax.numpy as jnp

    return corrected_pair(bi, bj, gi, gj, pi, pj, mi, mj, jnp)


def thc_pair_energies(mf, nocc, factors, folder, identity, correction, gpu):
    gaps = mf.mo_energy[None, nocc:] - mf.mo_energy[:nocc, None]
    if np.min(gaps) <= 0 or not np.isfinite(gaps).all():
        raise ValueError("Nonpositive or nonfinite canonical excitation gap.")
    pos, neg = correction if correction is not None else (None, None)

    def channel(a, i):
        return None if a is None else a[i]

    path = folder / "thc_pairs.npy"
    key = cache_key(POST_REV, identity, array_digest(mf.mo_coeff, mf.mo_energy))
    dispatch = TileDevice(gpu, "auto")
    with cache_writer(folder):
        rows, done = resumable_matrix(path, (nocc, nocc, 2), key, axis=0, order="C")
        for i in range(done, nocc):
            bi, gi = factors[i], gaps[i]
            pi, mi = channel(pos, i), channel(neg, i)
            device_i = None
            for j in range(i + 1):
                check_cancel()
                bj, gj = factors[j], gaps[j]
                pj, mj = channel(pos, j), channel(neg, j)

                def accelerated():
                    nonlocal device_i

                    def device(v):
                        return None if v is None else gpu.array(v)

                    if device_i is None:
                        device_i = tuple(device(v) for v in (bi, gi, pi, mi))
                    b, g, p, m = device_i
                    right = (b, g, p, m) if i == j else tuple(device(v) for v in (bj, gj, pj, mj))
                    bb, gg, pp, mm = right
                    return gpu.host(
                        gpu.call(
                            "MP2 occupied pair", corrected_pair_device, b, bb, g, gg, p, pp, m, mm
                        )
                    )

                value = dispatch.run(
                    "MP2 occupied pair",
                    lambda: corrected_pair(bi, bj, gi, gj, pi, pj, mi, mj, np),
                    accelerated if gpu else None,
                )
                if not np.isfinite(value).all():
                    raise ArithmeticError("Nonfinite MP2 pair energy")
                rows[i, j] = value * (1 if i == j else 2)
                progress_update(
                    "post_pair_live",
                    f"MP2 occupied pair ({i + 1}, {j + 1}) of {nocc} occupied orbitals",
                )
            commit_matrix(path, rows, key, i + 1)
    return rows


def native_mp2(mf, correlation_fit=True):
    mol = mf.mol
    solver = mp.MP2(mf)
    if correlation_fit:
        # Request a correlation-fitting basis, independent of THC and the JK-fitting basis.
        solver = solver.density_fit(auxbasis=df.make_auxbasis(mol, mp2fit=True))
    if hasattr(solver, "exclude_t1"):
        solver.exclude_t1 = True  # Compare the canonical doubles expression on identical orbitals.
    solver.max_memory, solver.verbose = mf.max_memory, 0
    if correlation_fit:
        solver.with_df.max_memory = solver.max_memory
    eris = solver.ao2mo()
    if correlation_fit and hasattr(eris, "get_occ_blk"):
        # The native restricted DF-MP2 kernel parallelizes occupied pairs in OpenMP.
        # Each pair calls GEMM. Give that inner multiplication one BLAS thread.
        with lib.with_omp_threads(lib.num_threads()), threadpool_limits(limits=1, user_api="blas"):
            solver.kernel(eris=eris, with_t2=False)
    else:
        solver.kernel(eris=eris, with_t2=False)
    result = dict(
        os=float(solver.e_corr_os), ss=float(solver.e_corr_ss), total=float(solver.e_corr)
    )
    if abs(result["total"] - result["os"] - result["ss"]) > 1e-9:
        raise ArithmeticError(
            "PySCF spin components do not reconstruct its MP2 correlation energy."
        )
    return eris, result


def reference_pair(eris, is_df, i, j, gaps):
    nv = gaps.shape[1]
    if is_df:
        # The recent PySCF DFMP2 interface exposes occupied blocks in-core and out-of-core.
        if hasattr(eris, "get_occ_blk"):
            bi, bj = eris.get_occ_blk(i, i + 1)[0], eris.get_occ_blk(j, j + 1)[0]
        else:
            bi, bj = (np.asarray(eris.ovL[k * nv : (k + 1) * nv]).reshape(nv, -1) for k in (i, j))
        integral = bi @ bj.T
    else:
        data = eris.ovov
        if data.ndim == 4:
            integral = np.asarray(data[i, :, j, :])
        else:
            integral = np.asarray(data[i * nv : (i + 1) * nv, j * nv : (j + 1) * nv])
    return (1 if i == j else 2) * pair_from_integrals(integral, gaps[i], gaps[j], np)


def pair_sample(n, fraction, seed):
    rng = np.random.default_rng(seed)
    strata = []
    for diagonal in (True, False):
        pairs = [(i, j) for i in range(n) for j in range(i + 1) if (i == j) == diagonal]
        if pairs:
            size = min(len(pairs), max(2, math.ceil(fraction * len(pairs))))
            sample = rng.choice(len(pairs), size=size, replace=False)
            strata.append((len(pairs), [pairs[k] for k in sample]))
    return strata


def residual_estimate(thc_pairs, strata, reference_terms, seed):
    """Estimate the known THC sum plus the population sum of exact-minus-THC residuals."""
    n = len(thc_pairs)
    estimate = float(thc_pairs[np.tril_indices(n)].sum())
    raw_estimate, variance, raw_variance, count = 0.0, 0.0, 0.0, 0
    for population, sample in strata:
        m = len(sample)
        ref = np.array([reference_terms[pair] for pair in sample])
        residual = ref - np.array([thc_pairs[i, j].sum() for i, j in sample])
        estimate += population * residual.mean()
        raw_estimate += population * ref.mean()
        if m < population:
            coefficient = population**2 * (1 - m / population) / m
            variance += coefficient * np.var(residual, ddof=1)
            raw_variance += coefficient * np.var(ref, ddof=1)
        count += m
    return dict(
        estimate_ha=estimate,
        naive_ha=raw_estimate,
        estimated_se_mha=1000 * np.sqrt(variance),
        naive_se_mha=1000 * np.sqrt(raw_variance),
        sampled=count,
        total=n * (n + 1) // 2,
        seed=seed,
        population="diagonal and off-diagonal occupied pairs",
    )


def sampled_residual(eris, is_df, thc_pairs, gaps, fraction, seed):
    strata = pair_sample(len(gaps), fraction, seed)
    terms = {}
    for _, sample in strata:
        for i, j in sample:
            check_cancel()
            terms[i, j] = reference_pair(eris, is_df, i, j, gaps).sum()
    return residual_estimate(thc_pairs, strata, terms, seed)


def restricted_orbitals(mf):
    """Place a fixed orbital set on an RHF object for the doubles-only comparison."""
    from pyscf import scf

    reference = scf.RHF(mf.mol)
    reference.mo_coeff = mf.mo_coeff
    reference.mo_energy = mf.mo_energy
    reference.mo_occ = mf.mo_occ
    reference.e_tot = mf.e_tot
    reference.converged = True
    reference.max_memory = mf.max_memory
    reference.verbose = 0
    return reference


def thc_doubles(mf, fit, folder, gpu):
    """Transform one occupied row at a time and include both signed response terms."""
    import shutil

    from gthc._core import runtime

    nocc = int(np.count_nonzero(mf.mo_occ))
    nv = mf.mo_coeff.shape[1] - nocc
    if nv <= 0:
        raise ValueError("Doubles require virtual orbitals.")
    folder.mkdir(parents=True, exist_ok=True)
    size = 8 * nocc * nv * fit.Y.shape[1]
    old = folder / "transition_factors.npy"
    if size - (old.stat().st_size if old.exists() else 0) > 0.95 * shutil.disk_usage(folder).free:
        raise OSError(f"Transition factors require {size / GIB:.2f} GiB on disk")
    identity = cache_key(fit.workdir.name, folder.name)
    transformed = transition_factors(
        mf, nocc, folder, fit.X, fit.Y, identity, runtime.RESOURCE_POLICY, gpu
    )
    occ, virt = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
    correction = tuple((occ.T @ operator @ virt).transpose(1, 2, 0) for operator in (fit.B, fit.A))
    pairs = thc_pair_energies(mf, nocc, transformed, folder, identity, correction, gpu)
    opposite, same = pairs[np.tril_indices(nocc)].sum(axis=0)
    return dict(os=opposite, ss=same, total=opposite + same), pairs


def compare_mp2(mf, fit, folder, gpu, pair_fraction=0, four_center=False):
    """Use identical occupied and virtual orbitals for THC and the PySCF reference."""
    reference = restricted_orbitals(mf)
    thc, pairs = thc_doubles(reference, fit, folder, gpu)
    eris, df_result = native_mp2(reference)
    delta = {key: 1000 * (thc[key] - df_result[key]) for key in thc}
    row = dict(df=df_result, thc=thc, components_mHa=delta, error_mHa=delta["total"])
    if pair_fraction:
        nocc = len(pairs)
        gaps = reference.mo_energy[None, nocc:] - reference.mo_energy[:nocc, None]
        row["pair_sample"] = sampled_residual(eris, True, pairs, gaps, pair_fraction, 431)
    if four_center:
        _, row["four_center"] = native_mp2(reference, False)
    return row
