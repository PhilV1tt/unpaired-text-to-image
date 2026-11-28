import numpy as np
import pytest
from scipy.stats import ortho_group

from control import residual


def test_residual_ignores_rotation_shift_and_scale() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 8))
    R = ortho_group.rvs(8, random_state=rng)
    assert residual(X, 3 * X @ R + 1) == pytest.approx(0, abs=1e-9)


def test_residual_of_two_orthogonal_embeddings_is_one() -> None:
    # arXiv:2611.16182, proposition 1: two blocks of orthogonal, centered, whitened functions
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 16))
    Q, _ = np.linalg.qr(X - X.mean(axis=0))  # (50, 16), orthonormal columns of mean 0
    assert residual(Q[:, :8], Q[:, 8:]) == pytest.approx(1)
