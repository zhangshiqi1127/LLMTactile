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


def test_low_load_reference_uses_only_loaded_motion():
    from .press_calibrated import load_window

    ref = {
        "xy": [
            [0, 0],
            [40, 0.4],
            [60, 0.5],
            *[[75 + i * 0.05, 1 + i * 0.25] for i in range(9)],
        ],
        "zero_std_N": 0.06,
    }
    loads, hand = load_window({"load_min_N": 0.5, "load_max_N": 1.25}, ref)
    np.testing.assert_allclose(hand, 0.2 * (loads - 0.5))
    assert loads[0] == 0.5 and loads[-1] == 1.25
    with pytest.raises(ValueError):
        load_window({"load_min_N": 0.1, "load_max_N": 1.25}, ref)


def test_short_cycle_contributes_only_to_empirical_response():
    from .press_self import learn

    xy = [[x, x / 10] for x in np.linspace(0, 8.5, 26)]
    c = {"xy": xy, "zero_std_N": 0.14}
    assert learn([c], preload_N=0.5)["peak_N"] == pytest.approx(0.85)
    with pytest.raises(ValueError, match="未覆盖"):
        travel(c, np.linspace(0.5, 1.25, 7))
    with pytest.raises(ValueError):
        learn([dict(c, zero_std_N=0.18)], preload_N=0.5)
