"""Public molecule-to-factors interface."""

from __future__ import annotations

import os
import subprocess
import sys
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyscf
from pyscf import gto

from ._core import runtime, storage
from .factors import THCFactors

# Increment when a change affects the numerical meaning or layout of checkpoints.
_CACHE_VERSION = 1


def build_thc(
    mol=None,
    basis=None,
    *,
    atom=None,
    unit: str = "Angstrom",
    charge: int = 0,
    spin: int = 0,
    cart: bool = False,
    sites_per_ao: float = 25,
    products_per_ao: float = 5.0,
    quad_tol: float = 1e-5,
    atomic_channels: int = 1,
    execution: str = "auto",
    threads: int | None = None,
    workdir: str | Path | None = None,
    verbose: bool = False,
    host_memory_fraction: float = 0.95,
    gpu_memory_fraction: float = 1.0,
) -> THCFactors:
    """Construct THC factors for a PySCF Mole or a geometry and Gaussian basis.

    Use build_thc(mol) for a built molecule, or build_thc(atom=..., basis=...).
    Geometry units default to Angstrom. The PySCF spin is N_alpha - N_beta.
    For ECPs and other custom settings supply a built Mole.

    sites_per_ao and products_per_ao set independent selection budgets.
    quad_tol controls the angular quadrature test. atomic_channels selects
    zero, one (default) or two molecular response directions. Zero still
    enforces fragment constraints. execution="auto" tries JAX GPUs, then CPU.
    threads caps the available CPU threads. Memory fractions tune tile planning.

    By default, temporary files are removed and the returned arrays live in RAM.
    A workdir retains content-keyed checkpoints and returns read-only memory
    maps for X and Y. Reuse the directory to resume an interrupted calculation.
    Set verbose=True to see the worker's progress.
    """
    if mol is not None and atom is not None:
        raise ValueError("Supply either mol or atom.")
    if isinstance(mol, gto.Mole):
        if basis is not None or charge or spin or cart or unit != "Angstrom":
            raise ValueError("Specify basis, unit, charge, spin and cart on the built Mole.")
        if not mol._built:
            raise ValueError("Build the PySCF Mole before calling build_thc.")
        if hasattr(mol, "lattice_vectors"):
            raise TypeError("Periodic cells are not supported.")
    else:
        geometry = mol if mol is not None else atom
        if geometry is None or basis is None:
            raise ValueError("Supply a built PySCF Mole or both atom and basis.")
        mol = gto.M(
            atom=geometry, basis=basis, unit=unit, charge=charge, spin=spin, cart=cart, verbose=0
        )
    if mol.nao < 1 or mol.natm < 1 or not np.isfinite(mol.atom_coords()).all():
        raise ValueError("A finite molecular geometry with a nonempty AO basis is required.")
    if type(atomic_channels) is not int or atomic_channels not in (0, 1, 2):
        raise ValueError("atomic_channels must be 0, 1 or 2.")
    if atomic_channels and mol.nelectron <= 0:
        raise ValueError("Use atomic_channels=0 for a system with no electrons.")
    if execution not in ("auto", "cpu"):
        raise ValueError("execution must be 'auto' or 'cpu'.")
    if threads is not None and (type(threads) is not int or threads < 1):
        raise ValueError("threads must be a positive integer or None.")
    for name, value in (
        ("sites_per_ao", sites_per_ao),
        ("products_per_ao", products_per_ao),
        ("quad_tol", quad_tol),
        ("host_memory_fraction", host_memory_fraction),
        ("gpu_memory_fraction", gpu_memory_fraction),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        if value < 0 or (value == 0 and name != "quad_tol"):
            raise ValueError(f"{name} must be positive (quad_tol may be zero).")
        if name.endswith("_fraction") and value > 1:
            raise ValueError(f"{name} cannot exceed 1.")
    if round(sites_per_ao * mol.nao) < 1:
        raise ValueError("sites_per_ao is too small to select one site.")

    settings = dict(
        sites_per_ao=float(sites_per_ao),
        products_per_ao=float(products_per_ao),
        quad_tol=float(quad_tol),
        atomic_channels=atomic_channels,
    )
    resources = dict(
        execution=execution,
        threads=runtime.available_cpu_threads(threads),
        host_memory_fraction=float(host_memory_fraction),
        gpu_memory_fraction=float(gpu_memory_fraction),
    )
    if workdir is not None:
        return _build(mol, settings, resources, Path(workdir).expanduser().resolve(), verbose, True)
    with TemporaryDirectory(prefix="gthc-") as tmp:
        return _build(mol, settings, resources, Path(tmp), verbose, False)


def _build(mol, settings, resources, root, verbose, persistent):
    # Raw PySCF environment offsets depend on dictionary iteration order.
    # Hash the actual shell data in AO order so another Python process can resume.
    identity = [
        (
            mol.bas_atom(i),
            mol.bas_angular(i),
            mol.bas_kappa(i),
            mol.bas_exp(i),
            mol.bas_ctr_coeff(i),
        )
        for i in range(mol.nbas)
    ]
    key = storage.cache_key(
        _CACHE_VERSION,
        pyscf.__version__,
        settings,
        identity,
        mol._atom,
        mol.atom_coords(),
        mol.atom_charges(),
        mol._atm[:, gto.NUC_MOD_OF],
        mol._basis,
        mol._ecp,
        mol._pseudo,
        mol.cart,
        mol.charge,
        mol.spin,
        mol.nelectron,
    )
    case = root / f"gthc-{key}"
    manifest = case / "complete.json"
    with storage.cache_writer(case):
        if not manifest.is_file():
            (case / "molecule.json").write_text(mol.dumps())
            storage.atomic_json(case / "settings.json", {**settings, **resources})
            _run_worker(case, resources["threads"], verbose)
        elif verbose:
            print(f"Reuse THC factors from {case}")
        sizes = storage.read_json(manifest)
        mmap = "r" if persistent else None
        x = np.load(case / "x/X.npy", mmap_mode=mmap, allow_pickle=False)
        y = np.load(case / "fit/Y_corrected.npy", mmap_mode=mmap, allow_pickle=False)
        with np.load(case / "atomic_model/channels.npz", allow_pickle=False) as data:
            a, b = data["removed"], data["added"]
        if (
            x.shape != (mol.nao, sizes["sites"])
            or y.shape != (sizes["sites"], sizes["rank"])
            or len(a) != settings["atomic_channels"]
        ):
            raise ValueError(f"Inconsistent factor dimensions in {case}. Use a fresh workdir.")
        return THCFactors(x, y, a, b, case if persistent else None)


def _run_worker(case, threads, verbose):
    """Isolate PySCF, BLAS, JAX and scratch settings from the caller's process."""
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = str(threads)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    package_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
    process = subprocess.run(
        [sys.executable, "-m", "gthc._worker", str(case)],
        env=env,
        stdout=None if verbose else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if process.returncode:
        detail = process.stderr.strip() or f"worker exited with status {process.returncode}"
        raise RuntimeError(f"THC construction failed.\n{detail}")
    if verbose and process.stderr:
        print(process.stderr, file=sys.stderr, end="")
