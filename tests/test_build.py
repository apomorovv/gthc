"""End-to-end CPU regressions using molecular inputs and independent PySCF integrals."""

import numpy as np
import pytest
from pyscf import gto, lib, scf

from gthc import build_thc

H2 = "H 0 0 0; H 0 0 0.74"
WATER = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"


def test_short_example_and_model_response():
    fit = build_thc(atom=H2, basis="sto-3g", execution="cpu", threads=1)
    assert fit.workdir is None and type(fit.X) is np.ndarray
    assert fit.X.shape[0] == 2 and fit.Y.shape[1] == 3
    assert fit.A.shape == fit.B.shape == (1, 2, 2)
    np.testing.assert_allclose(np.linalg.norm(fit.X, axis=0), 1.0, atol=1e-13)
    mol = gto.M(atom=H2, basis="sto-3g", verbose=0)
    # One normalized s AO per H makes the model density the identity.
    with lib.with_omp_threads(1):
        j, k = scf.hf.get_jk(mol, np.eye(2))
    actual_j, actual_k = fit.get_jk(np.eye(2))
    np.testing.assert_allclose(actual_j, j, atol=1e-11, rtol=0)
    np.testing.assert_allclose(actual_k, k, atol=2e-5)
    assert fit.eri(0, 0, 1, 1) == pytest.approx(0.5699953927, abs=1e-7)


def test_water_regression_and_restart(tmp_path, monkeypatch):
    mol = gto.M(atom=WATER, basis="cc-pvdz", verbose=0)
    fit = build_thc(mol, workdir=tmp_path, execution="cpu", threads=2)
    assert isinstance(fit.Y, np.memmap)
    assert not fit.X.flags.writeable
    assert "Z" not in vars(fit)
    # Values from the supplied v3 constructor. The interaction is invariant to
    # rotations of the selected Coulomb basis and small changes in tile schedules.
    assert fit.eri(0, 0, 0, 0) == pytest.approx(4.73826341376, abs=2e-6)
    assert fit.eri(0, 0, 1, 1) == pytest.approx(1.81027299839, abs=2e-6)
    with lib.with_omp_threads(1):
        dm = scf.hf.init_guess_by_minao(mol)
        ref = scf.hf.get_jk(mol, dm)
    for actual, exact in zip(fit.get_jk(dm, block_size=137), ref):
        assert np.linalg.norm(actual - exact) < 5e-5 * np.linalg.norm(exact)

    # Simulate an interruption between the fragment and molecular corrections.
    (fit.workdir / "complete.json").unlink()
    (fit.workdir / "atomic_model.json").unlink()
    (fit.workdir / "atomic_model/channels.npz").unlink()
    resumed = build_thc(WATER, "cc-pvdz", workdir=tmp_path, threads=1, execution="cpu")
    assert fit.workdir == resumed.workdir
    np.testing.assert_allclose(resumed.B, fit.B)
    monkeypatch.setattr("gthc.build._run_worker", lambda *args: pytest.fail("unexpected rebuild"))
    again = build_thc(mol, workdir=tmp_path)
    np.testing.assert_array_equal(again.Y, fit.Y)


def test_charge_spin_cart_and_channels(tmp_path):
    control = build_thc(
        H2,
        "sto-3g",
        charge=1,
        spin=1,
        cart=True,
        atomic_channels=0,
        workdir=tmp_path,
        execution="cpu",
        threads=1,
    )
    assert control.A.shape == (0, 2, 2)
    radial = build_thc(
        H2,
        "cc-pvdz",
        atomic_channels=2,
        threads=1,
        execution="cpu",
        workdir=tmp_path,
        sites_per_ao=8,
        products_per_ao=3,
    )
    assert radial.A.shape == radial.B.shape == (2, 10, 10)
    assert radial.Y.shape[1] <= 30 and radial.X.shape[1] <= 80
    assert radial.workdir != control.workdir


@pytest.mark.parametrize(
    "options",
    [
        {"sites_per_ao": 0},
        {"products_per_ao": -1},
        {"threads": 0},
        {"execution": "invalid"},
        {"atomic_channels": 3},
        {"quad_tol": np.nan},
        {"host_memory_fraction": 1.2},
        {"gpu_memory_fraction": 0},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        build_thc(H2, "sto-3g", **options)


def test_invalid_molecule():
    with pytest.raises(ValueError, match="basis"):
        build_thc(atom=H2)
    with pytest.raises(ValueError, match="Build"):
        build_thc(gto.Mole())
