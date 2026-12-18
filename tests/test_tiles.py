"""Exercise the large-system solver on very small, uneven CPU tiles."""

import numpy as np

from gthc._core import block_solve, linear, runtime, tiles


def test_blocked_solve(tmp_path):
    rng = np.random.default_rng(3245)
    x = rng.normal(size=(9, 23))
    x /= np.linalg.norm(x, axis=0)
    h = rng.normal(size=(23, 11))
    rhs = tmp_path / "rhs.npy"
    np.save(rhs, h)
    result = tmp_path / "y.npy"
    lower = tmp_path / "lower"
    policy = runtime.ResourcePolicy(runtime.FitSettings())
    config = dict(mode="out-of-core", block=5, target_k=h.shape[1])
    info = linear.factor_grid(x, lower, config, policy, None)
    block_solve.solve(x, rhs, lower, result, policy, None)
    gram = (x.T @ x) ** 2 + np.eye(23) * info["grid_shift"]
    np.testing.assert_allclose(np.load(result), np.linalg.solve(gram, h), rtol=1e-9, atol=1e-10)


def test_projection_tile():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(9, 23))
    phi = rng.normal(size=(8, 9))
    values = rng.normal(size=(8, 11))
    packet = (None, values, None, None, None)
    got = tiles.host_delta(x, np.arange(9), phi, packet)
    expected = (x.T @ phi.T) ** 2 @ values
    np.testing.assert_allclose(got, expected)
