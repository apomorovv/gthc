"""Compare with explicit tiny AO tensors, independent of the construction code."""

import numpy as np
import pytest

from gthc import THCFactors


@pytest.mark.parametrize("channels", [0, 1, 2])
def test_contractions_and_archive(tmp_path, channels):
    rng = np.random.default_rng(212)
    x = rng.normal(size=(4, 7))
    y = rng.normal(size=(7, 5))
    response = rng.normal(size=(2, channels, 4, 4))
    a, b = (response + response.swapaxes(-1, -2)) / 2
    fit = THCFactors(x, y, a, b)
    # A full four-index tensor is useful only as a small independent test oracle.
    pairs = np.einsum("ig,jg,ga->ija", x, x, y)
    eri = np.einsum("ija,kla->ijkl", pairs, pairs)
    eri -= np.einsum("aij,akl->ijkl", a, a)
    eri += np.einsum("aij,akl->ijkl", b, b)
    assert fit.eri(1, 0, 3, 2) == pytest.approx(eri[1, 0, 3, 2])
    d = rng.normal(size=(4, 4))
    dm = d + d.T
    ref = np.einsum("ijkl,kl->ij", eri, dm), np.einsum("ikjl,kl->ij", eri, dm)
    for width in (1, 3, 7, 12):
        np.testing.assert_allclose(fit.get_jk(dm, block_size=width), ref, atol=1e-11)
    coulomb, exchange = fit.get_jk(dm, with_k=False)
    np.testing.assert_allclose(coulomb, ref[0], atol=1e-11)
    assert exchange is None
    assert "Z" not in vars(fit)
    np.testing.assert_allclose(fit.Z, y @ y.T)
    assert fit.Z is fit.Z
    path = tmp_path / "factors.npz"
    fit.save(path)
    with np.load(path) as saved:
        assert set(saved.files) == {"X", "Y", "A", "B"}
    restored = THCFactors.load(path)
    np.testing.assert_allclose(restored.get_jk(dm), ref, atol=1e-11)
    with pytest.raises(IndexError):
        fit.eri(-1, 2, 3, 1)
    with pytest.raises(ValueError, match="symmetric"):
        fit.get_jk(d)
