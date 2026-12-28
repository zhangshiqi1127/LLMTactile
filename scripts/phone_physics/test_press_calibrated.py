import numpy as np
import pytest

from .press_calibrated import estimate, travel


def test_known_modulus_with_pose_and_hand_offset():
    loads = np.linspace(1.0, 4.0, 13)
    hand = 0.22 * (loads - 1)
    depth = np.linspace(0.05, 10, 200)
    curve = np.c_[depth, depth**1.5]
    mpa = 0.2
    expected = (loads / mpa) ** (2 / 3) - (1 / mpa) ** (2 / 3) + hand
    y = np.stack([expected + 16, expected - 3])
    fit = estimate(curve, loads, y, hand)
    assert fit["E_Pa"] == pytest.approx(mpa * 1e6, rel=0.005)
    assert not fit["at_limit"]
    np.testing.assert_allclose(fit["predicted_mm"], expected, atol=0.02)
    assert estimate(curve, loads, y, hand * 0)["E_Pa"] < fit["E_Pa"]


def test_solver_exposes_unsupported_depth():
    fit = estimate(
        [[1, 1], [2, 2]],
        np.array([1.0, 2.0, 3.0]),
        np.array([[0.0, 3.0, 6.0]]),
        np.zeros(3),
    )
    assert fit["at_limit"]
    assert fit["depths_mm"][1] <= 2.0


def test_reject_sparse_crossings_and_noisy_preload():
    loads = np.linspace(1.0, 4.0, 13)
    c = {"xy": [[0, 0], [1, 1], [2, 4]], "zero_std_N": 0.05}
    with pytest.raises(ValueError, match="采样不足"):
        travel(c, loads)
    with pytest.raises(ValueError, match="零点噪声"):
        travel(dict(c, zero_std_N=0.34), loads)
    with pytest.raises(ValueError, match="未覆盖"):
        travel(c, np.arange(1.0, 6.0))
