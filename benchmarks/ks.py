"""Fixed-density and relaxed Kohn–Sham comparisons at a shared XC quadrature."""

import numpy as np
from pyscf import dft, lib
from scipy import linalg
from threadpoolctl import threadpool_limits


def density_subspace(c0, c1, overlap):
    sv = np.minimum(linalg.svdvals(c0.T @ overlap @ c1), 1.0)
    return dict(lost_occupied=float(len(sv) - sv @ sv), min_cosine=float(sv[-1]))


def fock_audit(c, eps, nocc, delta):
    """Diagonalize the trial Fock matrix in the reference orthonormal MO basis."""
    if not nocc or nocc == len(eps):
        return dict(
            reference_gap_ha=None,
            virtual_minus_occupied_ha=None,
            lost_occupied=0.0,
            min_cosine=1.0,
            occupied_virtual_fro_ha=0.0,
        )
    error = c.T @ delta @ c
    f = np.diag(eps) + (error + error.T) / 2
    _, new = linalg.eigh(f, check_finite=False)
    occ_max = linalg.eigvalsh(f[:nocc, :nocc], subset_by_index=[nocc - 1, nocc - 1])[0]
    virt_min = linalg.eigvalsh(f[nocc:, nocc:], subset_by_index=[0, 0])[0]
    sv = np.minimum(linalg.svdvals(new[:nocc, :nocc]), 1.0)
    return dict(
        reference_gap_ha=float(eps[nocc] - eps[nocc - 1]),
        virtual_minus_occupied_ha=float(virt_min - occ_max),
        lost_occupied=float(nocc - sv @ sv),
        min_cosine=float(sv[-1]),
        occupied_virtual_fro_ha=float(np.linalg.norm(f[nocc:, :nocc])),
    )


def same_branch(audit):
    gap = audit["virtual_minus_occupied_ha"]
    return (gap is None or gap > 0) and audit["min_cosine"] > np.sqrt(0.5)


class XCIntegrator(dft.numint.NumInt):
    """Give the PySCF quadrature its OpenMP team without a competing BLAS team."""

    def nr_rks(self, *args, **kwargs):
        with threadpool_limits(limits=1, user_api="blas"):
            return super().nr_rks(*args, **kwargs)


def measure_at_reference(trial, data, ax, precomputed=None):
    mol, hcore = trial.mol, trial.get_hcore()
    c, occ = data["C"], data["occ"]
    dm = lib.tag_array(data["D"], mo_coeff=c, mo_occ=occ)
    if precomputed is None:
        j, k = trial.get_jk(mol, dm, with_k=ax != 0)
    else:
        j, k = precomputed
    dj = j - data["j"]
    dx = ax * k - data["ak"] if ax != 0 else np.zeros_like(j)
    de_j, de_x = 0.5 * np.vdot(dm, dj).real, -0.25 * np.vdot(dm, dx).real
    delta_f = dj - 0.5 * dx
    v = lib.tag_array(
        data["v"] + delta_f,
        ecoul=float(data["ecoul"] + de_j),
        exc=float(data["exc"] + de_x),
        vj=j,
        vk=ax * k if ax != 0 else None,
    )
    energy = trial.energy_tot(dm=dm, h1e=hcore, vhf=v)
    if abs(energy - float(data["energy"]) - de_j - de_x) > 2e-7:
        raise ArithmeticError(
            "The fixed-density J and exchange terms did not reconstruct the energy."
        )
    errors = dict(
        fixed_mha=1e3 * (energy - float(data["energy"])),
        j_mha=1e3 * de_j,
        exact_exchange_mha=1e3 * de_x,
        j_relative=float(np.linalg.norm(dj) / np.linalg.norm(data["j"])),
        k_relative=float(np.linalg.norm(dx) / np.linalg.norm(data["ak"])) if ax else None,
    )
    audit = fock_audit(c, data["eps"], int((occ > 0).sum()), delta_f)
    if (
        ax
        and audit["virtual_minus_occupied_ha"] is not None
        and audit["virtual_minus_occupied_ha"] <= 0
    ):
        n = int((occ > 0).sum())
        for key, change in (("native_j_gap_ha", -0.5 * dx), ("native_k_gap_ha", dj)):
            audit[key] = fock_audit(c, data["eps"], n, change)["virtual_minus_occupied_ha"]
    return dm, v, float(energy), errors, audit


def functional_spec(name):
    if name == "B2PLYP":
        return "0.53*HF + 0.47*GGA_X_B88, 0.73*GGA_C_LYP", 0.53
    return name, {"PBE": 0.0, "PBE0": 0.25}[name]


class SelectedRKS(dft.rks.RKS):
    """PySCF evaluates XC on the same grid as its DF reference."""

    _keys = {"fit"}

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        if omega not in (None, 0) or hermi != 1:
            raise ValueError("Use a real symmetric density and full-range integrals.")
        if dm is None:
            dm = self.make_rdm1()
        j, k = self.fit.get_jk(dm, with_k=with_k)
        return j if with_j else None, k


def compare_ks(name, hf, fit, folder, gpu, level=3, relax=True):
    """Compare J/K at a common DF density before optional matched-start relaxation."""
    from .correlation import native_mp2, restricted_orbitals, thc_doubles

    mol = hf.mol
    xc, fraction = functional_spec(name)
    ref = dft.RKS(mol).density_fit()
    ref.grids.level = level
    ref.grids.build(with_non0tab=True)
    trial = SelectedRKS(mol)
    trial._numint = XCIntegrator()
    trial.grids = ref.grids
    trial.fit = fit
    trial.direct_scf = False
    for model in (ref, trial):
        model.xc = xc
        model.conv_tol = 1e-9
        model.max_cycle = 100
        model.chkfile = None

    start = hf.make_rdm1()
    with threadpool_limits(limits=1, user_api="blas"):
        ref.kernel(dm0=start)
        if not ref.converged:
            raise ArithmeticError(f"DF-{name} did not converge")
        dm = ref.make_rdm1()
        v = ref.get_veff(mol, dm)
    data = dict(
        C=ref.mo_coeff,
        eps=ref.mo_energy,
        occ=ref.mo_occ,
        D=dm,
        energy=ref.e_tot,
        j=v.vj,
        ak=v.vk,
        v=np.asarray(v),
        exc=v.exc,
        ecoul=v.ecoul,
    )
    _, _, fixed, errors, audit = measure_at_reference(trial, data, fraction)
    row = dict(
        scope="relaxed" if relax else "fixed",
        audit=audit,
        df_Ha=ref.e_tot,
        fixed_Ha=fixed,
        fixed_mHa=errors["fixed_mha"],
        orbital_errors=errors,
    )
    if relax:
        if not same_branch(audit):
            return dict(row, status="orbital audit failed", error_mHa=None)
        trial.kernel(dm0=start)
        if not trial.converged:
            return dict(row, status="not converged", error_mHa=None)
        occ = ref.mo_occ > 0
        row["subspace"] = density_subspace(
            ref.mo_coeff[:, occ],
            trial.mo_coeff[:, trial.mo_occ > 0],
            mol.intor_symmetric("int1e_ovlp"),
        )
        if row["subspace"]["min_cosine"] <= np.sqrt(0.5):
            return dict(row, status="different orbital branch", error_mHa=None)
        row["cycles"] = getattr(trial, "cycles", None)
        row["thc_Ha"] = trial.e_tot
    else:
        row["thc_Ha"] = fixed
    if name == "B2PLYP":
        native = restricted_orbitals(ref)
        _, df_pt = native_mp2(native)
        fixed_pt, _ = thc_doubles(native, fit, folder / "b2_native", gpu)
        active_pt = fixed_pt
        if relax:
            active_pt, _ = thc_doubles(trial, fit, folder / "b2_relaxed", gpu)
        row["df_Ha"] += 0.27 * df_pt["total"]
        row["fixed_Ha"] += 0.27 * fixed_pt["total"]
        row["thc_Ha"] += 0.27 * active_pt["total"]
        row["fixed_mHa"] = 1000 * (row["fixed_Ha"] - row["df_Ha"])
        row["pt2"] = dict(df=df_pt, fixed=fixed_pt, active=active_pt)
    row["error_mHa"] = 1000 * (row["thc_Ha"] - row["df_Ha"])
    return row
