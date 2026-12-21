"""Shared calibration and continuous capture controls without external assets."""

import os
from unittest.mock import patch

import numpy as np
import pytest

from .press import intervals, loading_windows, policy
from .press_self import learn, other_contact
from .press_shared import LOADS, build_reference, matched_controls, solve, travel


def test_completed_key_hold_and_tap():
    names = [
        "baseline",
        "e",
        "finished",
        "release",
        "hold_e",
        "release",
        "q",
        "finished",
        "e",
        "halt",
    ]
    moves = [
        {"event": e, "monotonic_ns": i * 10**9, "pose": [0, 0, 0.1]}
        for i, e in enumerate(names)
    ]
    stops, _, last = intervals(moves, 0, 10, multi=True)
    assert len(stops) == 2 and last == "halt"
    w = loading_windows(moves, 0, 10)
    assert w[0] == {"start": 1.0, "end": 6.0, "continuous": True}
    assert w[1]["end"] is None
    assert loading_windows(moves[:6], 0, 5.5)[0]["end"] == 5.5


def test_persistent_other_digit_is_not_new_contact():
    z = np.zeros((50, 5))
    t = np.linspace(0.0, 0.49, len(z))
    z[:, 2] = 1.3
    base = z[0].copy()
    assert other_contact(t, z > 0.2, z, base, 1) is None
    z[20:, 2] += 0.8
    assert other_contact(t, z > 0.2, z, base, 1) == pytest.approx(0.2)


def test_project_soft_policy():
    assert policy("apple")["body"] == "rigid"
    for name in ("Sponge", "Mini_bread", "Squeeze_toy"):
        assert policy(name) == {"split": "train", "body": "soft"}
    with patch.dict(os.environ, FRONTEND_HOLDOUT=""), pytest.raises(ValueError):
        policy("orange")


def example(name="A", body="rigid", split="train"):
    def row(s, role):
        y = np.linspace(0, 4, 51)
        return {
            "rotation": np.eye(3).tolist(),
            "role": role,
            "zero_std_N": 0.05,
            "xy": np.c_[s * y, y].tolist(),
        }

    return {
        "name": name,
        "summary": {"body": body, "split": split},
        "finger": "index",
        "rate_mm_s": 8.0,
        "steps_mm": [2.0],
        "cycles": [row(0.7, "fit"), row(99, "test")],
    }


def test_no_contamination_by_holdout_or_different_protocol():
    a = example()
    b = example("B")
    bank = build_reference(
        [a, b, example("C", split="test"), example("D", body="soft")]
    )
    assert len(bank["controls"]) == 2
    ref = matched_controls(a, bank)
    assert list(ref) == ["B"]
    np.testing.assert_allclose(ref["B"], 0.7 * (LOADS - 1.0))
    a["rate_mm_s"] = 4.0
    assert not matched_controls(a, bank)
    b["cycles"][0]["xy"] = b["cycles"][0]["xy"][:12]
    assert travel(b["cycles"][0]) is None


def test_material_recovery_with_series_travel_and_unknown_origin():
    model = {"curve": [[0.5, 5], [10, 100], [15, 150]]}
    hand = 0.71 * (LOADS - 1)
    # E = 50 kPa, response 0.5 N/mm at 10 N/mm/MPa.
    data = np.array([hand + 2 * (LOADS - 1.0)])
    result = solve(model, data, hand)
    assert result["E_candidate_Pa"] == pytest.approx(50000, rel=0.01)
    assert not result["at_limit"]
    assert solve(model, data, hand * 0)["E_candidate_Pa"] < 41000
    with pytest.raises(ValueError):
        solve({"curve": [[1.0, 1.0]]}, data, hand)


def test_weak_preload_stays_above_noise():
    c = example()["cycles"][0]
    c["xy"] = c["xy"][:13]
    c["zero_std_N"] = 0.09
    result = learn([c])
    assert result["preload_N"] == pytest.approx(0.27)


def test_reused_reference_checked_against_current_split():
    from .press_shared import apply

    for name in ("orange", "Squeeze_toy", "other"):
        with patch.dict(os.environ, FRONTEND_HOLDOUT="1"), pytest.raises(
            ValueError, match="训练集刚体"
        ):
            apply({"results": []}, build_reference([example(name)]))


def test_hold_only_and_mixed_speed():
    from .press_reference import speed

    moves = [{"event": "hold_e", "speed_mm_s": 8}]
    assert speed(moves) == 8
    assert speed(moves + [{"event": "e", "speed_mm_s": 4}]) is None


def test_default_uses_same_material_assumption_as_asset():
    from .press import new_config

    cfg = new_config(
        "sample",
        {"features": {"observation.images.cam_front": {"shape": [360, 640, 3]}}},
        {1: 10},
        ["Sponge"],
    )
    assert cfg["episodes"][0]["nu_assumed"] == 0.22


def test_target_digit_must_rise_even_after_sensor_reset():
    from .press_self import target_contact

    t = np.arange(100) / 100.0
    z = np.full_like(t, 1.5)
    assert target_contact(t, z > 0.2, z, 1.5) is None
    z[30:] = 0.0
    z[65:] = 0.6
    assert target_contact(t, z > 0.2, z, 1.5) == pytest.approx(0.65)
