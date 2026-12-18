"""Compare molecular energies at a shared density and optionally run KS and correlation studies."""

import numpy as np
from pyscf import gto, scf
from threadpoolctl import threadpool_limits

from gthc._core import runtime, storage

from . import common
from .catalog import CATALOG

PRIMARY = (
    "benzene",
    "water1_qz",
    "formaldehyde",
    "glycine",
    "uracil",
    "naphthalene_tz",
    "caffeine",
    "naphthalene_qz",
    "caffeine_dimer",
    "pyrene",
    "c60",
    "water18_qz",
    "water24_qz",
)
TRANSFER = ("benzene_tz", "naphthalene_def2", "water1_aug", "water2_aug", "glucose_tz", "alkane40")
METHODS = ("HF", "PBE", "PBE0", "MP2", "B2PLYP")


def compare(dm, j, k, j0, k0):
    delta_j = float(500 * np.vdot(dm, j - j0))
    delta_k = float(-250 * np.vdot(dm, k - k0))
    return dict(
        relative_J=np.linalg.norm(j - j0) / np.linalg.norm(j0),
        relative_K=np.linalg.norm(k - k0) / np.linalg.norm(k0),
        delta_J_mHa=delta_j,
        delta_K_mHa=delta_k,
        error_mHa=delta_j + delta_k,
    )


def hf_reference(mol, fit):
    """One DF-RHF density, three J/K evaluations. No orbital relaxation in the differences."""
    hf = scf.RHF(mol).density_fit()
    hf.chkfile = None
    hf.conv_tol = 1e-9
    with threadpool_limits(limits=1, user_api="blas"):
        hf.kernel()
        if not hf.converged:
            raise ArithmeticError("DF-RHF failed to converge.")
        dm = hf.make_rdm1()
        df_jk = hf.get_jk(mol, dm)
        direct = scf.RHF(mol)
        direct.direct_scf_tol = 1e-13
        ref = scf.hf.get_jk(mol, dm, vhfopt=direct.init_direct_scf(mol))
    thc = fit.get_jk(dm)
    common_energy = mol.energy_nuc() + np.vdot(dm, hf.get_hcore())
    energies = {
        label: float(common_energy + np.vdot(dm, 0.5 * j - 0.25 * k))
        for label, (j, k) in (("direct", ref), ("df", df_jk), ("thc", thc))
    }
    result = compare(dm, *thc, *ref)
    result.update(
        energy_Ha=energies,
        df_versus_direct=compare(dm, *df_jk, *ref),
        thc_versus_df=compare(dm, *thc, *df_jk),
    )
    if abs(1000 * (energies["thc"] - energies["direct"]) - result["error_mHa"]) > 2e-6:
        raise ArithmeticError("HF energy and J/K differences disagree.")
    return hf, result


def run_case(name, args):
    item = CATALOG[name]
    mol = gto.M(
        atom=item["geometry"], basis=args.basis or item["basis"], unit="Angstrom", verbose=0
    )
    if not args.basis and mol.nao != item["nao"]:
        raise ValueError(f"Unexpected AO count for {name}")
    fit, out, row = common.construct(name, mol, args, "accuracy")
    if args.construction_only:
        return row
    hf, result = hf_reference(mol, fit)
    measurements = {"HF": result}
    gpu = None
    if args.benchmark_jk or {"MP2", "B2PLYP"}.intersection(args.methods):
        gpu = runtime.open_gpu(args.execution, runtime.RESOURCE_POLICY)
    if args.benchmark_jk:
        row.update(common.benchmark_jk(fit, hf.mo_coeff[:, hf.mo_occ > 0], out, args, gpu))
    for method in dict.fromkeys(["HF", *args.methods]):
        if method == "MP2":
            from .correlation import compare_mp2

            measurements[method] = compare_mp2(
                hf, fit, out / "mp2", gpu, args.pair_fraction, args.four_center
            )
        elif method != "HF":
            from .ks import compare_ks

            measurements[method] = compare_ks(
                method, hf, fit, out, gpu, args.ks_grid_level, relax=args.ks_mode == "relaxed"
            )
        details = measurements[method]
        delta = details["error_mHa"]
        row[method + "_mHa"] = delta
        if delta is not None:
            details["status"] = "PASS" if abs(delta) <= 1000 / 627.509474 else "FAIL"
        print(f"  {method} error (mHa) {delta} | {details['status']}")
        storage.atomic_json(out / "accuracy.json", measurements)
    return row


def main():
    cli = common.parser(__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--systems", nargs="+", choices=sorted(CATALOG), default=["water_example"])
    group.add_argument("--suite", choices=["primary", "transfer", "all"])
    cli.add_argument("--basis", help="Replace the catalog basis for the selected cases")
    cli.add_argument("--construction-only", action="store_true")
    cli.add_argument("--methods", nargs="+", choices=METHODS, default=["HF"])
    cli.add_argument("--ks-mode", choices=["relaxed", "fixed"], default="relaxed")
    cli.add_argument("--ks-grid-level", type=int, default=3)
    cli.add_argument("--pair-fraction", type=float, default=0, help="Fraction of MP2 pairs sampled")
    cli.add_argument("--four-center", action="store_true", help="Also compute conventional MP2")
    args = common.configure(cli)
    if args.construction_only and args.benchmark_jk:
        cli.error("Timing at the HF density requires molecular validation.")
    if not 0 <= args.pair_fraction <= 1 or args.ks_grid_level < 0:
        cli.error("Use a pair fraction in [0,1] and a nonnegative grid level.")
    systems = {"primary": PRIMARY, "transfer": TRANSFER, "all": PRIMARY + TRANSFER}.get(
        args.suite, args.systems
    )
    rows = []
    with threadpool_limits(limits=args.threads, user_api="blas"):
        for name in dict.fromkeys(systems):
            rows.append(run_case(name, args))
            common.summary(args.output, "molecular_accuracy", rows)


if __name__ == "__main__":
    main()
