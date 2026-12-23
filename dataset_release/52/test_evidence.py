"""Offline regression checks for the 52-object release. No simulator is started."""

from copy import deepcopy
from importlib import import_module

import numpy as np
import pytest

ev = import_module("dataset_release.52.evidence")
OBS = ev.read(ev.OBS)
CONTACTS = ev.read("dataset_release/52/interaction_candidates.json")["objects"]


def test_contact_group_is_the_resampling_unit():
    stats = ev.contact_stats([0.25, 0.5, 0.75])
    assert stats["group_loo_mae"] == pytest.approx(0.25)
    assert stats["drop_one_span"] == [0.375, 0.625]
    assert "group_loo_mae" not in ev.contact_stats([0.3, 0.4])
    assert ev.contact_stats([0.4])["mad"] is None
    assert ev.contact_stats([]) is None
    with pytest.raises(ValueError):
        ev.contact_stats([0.4, np.nan])


def test_conflicting_batches_are_not_pooled():
    sid = "ph_kiwifruit"
    slide = ev.read("dataset_release/52/simulation/new_04.json")["identification"][
        "contact_index"
    ]
    result = ev.friction_trials(slide, OBS["sliding"][sid])
    assert len(result["per_record"]) == 2
    assert "selected" not in result
    assert slide["observed_range"] is None
    assert slide["value"] == CONTACTS[sid]["reference_friction"]


def test_check_does_not_define_trace_support():
    x = deepcopy(OBS["press"]["ph_apple"])
    full = ev.press_trace(x)
    assert x["cycles"].pop()["role"] == "test"
    partial = ev.press_trace(x)
    assert "repeat_mae_mm" in full and "repeat_mae_mm" not in partial
    assert partial["load_N"] == full["load_N"]
    assert partial["fit_mean_travel_mm"] == full["fit_mean_travel_mm"]


@pytest.mark.parametrize(
    "sid", [sid for sid, row in OBS["press"].items() if row.get("fit")]
)
def test_fit_separate_from_third_cycle_selection(sid):
    f = deepcopy(OBS["press"][sid]["fit"])
    check = CONTACTS[sid]["press_selection"]
    actual = ev.bounded_fit(f, check["original_Pa"])
    assert actual["candidate_Pa"] == pytest.approx(check["candidate_Pa"])
    assert actual["train_worst_rmse_mm"][1] <= actual["train_worst_rmse_mm"][0]
    f["test_mm"][-1] += 10
    edited = ev.bounded_fit(f, check["original_Pa"])
    assert actual["candidate_Pa"] == edited["candidate_Pa"]
    assert actual["candidate_check_mae_mm"] != edited["candidate_check_mae_mm"]


def test_shell_gate_requires_both_assumptions_and_reversible_loading():
    sid = "ph_thin_plastic_cup"
    f = deepcopy(OBS["press"][sid]["fit"])
    base = CONTACTS[sid]["press_selection"]["original_Pa"]
    selected = ev.material_analysis(f, base, False)
    assert selected["adopt"] and not ev.material_analysis(f, base, True)["adopt"]
    f["test_mm"] = selected["original_mm"]
    assert not ev.material_analysis(f, base, False)["adopt"]
    f["test_mm"] = []
    with pytest.raises(ValueError):
        ev.bounded_fit(f, base)


cal = import_module("dataset_release.52.calibration")


def test_contact_requires_both_methods_and_paired_positions():
    samples = deepcopy(OBS["sliding"]["ph_icecream_cone"])
    result = cal.slide_review(samples)
    assert result["adopt"] and result["common_groups"] == 8
    assert np.all(np.less(result["new_mae"], result["old_mae"]))
    assert result["paired_median_mu"] == pytest.approx(
        CONTACTS["ph_icecream_cone"]["selected"]["friction"]
    )
    assert not cal.slide_review(samples[:4])["adopt"]
    for x in samples:
        x["cop_gap_mm"] = 6
    assert not cal.slide_review(samples)["adopt"]
    samples[0]["lag_mu"][0] = np.nan
    with pytest.raises(ValueError):
        cal.slide_review(samples)


def test_plane_check_keeps_cycle_order_and_excludes_mismatched_datum():
    row = deepcopy(OBS["press"]["ph_apple"])
    assert cal.height_record(row)["range_mm"] > 0
    row["cycles"][0]["datum"]["xy_gap_mm"] = 6
    row["cycles"][1]["datum"]["pose_gap_deg"] = 6
    check = cal.height_record(row)
    assert check["heights_mm"][:2] == [None, None] and check["range_mm"] is None
    row["cycles"][2].pop("datum")
    assert cal.height_record(row) is None


def test_implicit_elastic_energy_gradient_and_rigid_motion():
    from scripts.phone_physics.press_fem import energy

    def evaluate(x):
        return energy(
            x,
            np.array([[0, 1, 2, 3]], np.int32),
            np.eye(3)[None],
            np.array([1 / 6]),
            0.4,
            0.7,
            np.empty((0, 3), np.int64),
            np.ones((1, 3)) / 3,
            np.empty((0, 1)),
            1.0,
            np.zeros(3),
            3.0,
            True,
        )

    F = np.array([[0.9, 0.3, 0.11], [0.1, 1.05, -0.2], [-0.15, 0.05, 0.8]])
    x = np.vstack([np.zeros(3), F.T])
    a, g, *_ = evaluate(x)
    s = np.linalg.svd(F, compute_uv=False)
    assert a == pytest.approx(
        (0.4 * ((s - 1) ** 2).sum() + 0.35 * (s.sum() - 3) ** 2) / 6, abs=1e-12
    )
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    b, h, *_ = evaluate(x @ rotation + np.array([0.4, 0.2, -0.3]))
    assert b == pytest.approx(a, abs=1e-12)
    np.testing.assert_allclose(h, g @ rotation, atol=1e-11)
    for index in np.ndindex(x.shape):
        dx = np.zeros_like(x)
        dx[index] = 1.0e-6
        assert g[index] == pytest.approx(
            (evaluate(x + dx)[0] - evaluate(x - dx)[0]) / 2.0e-6, abs=1.0e-8
        )
    assert np.isinf(evaluate(x[[0, 2, 1, 3]])[0])


def test_corotated_prefix_does_not_extrapolate():
    laws = ev.read("dataset_release/52/corotated.json")
    full = []
    for sid, curve in laws.items():
        obj = CONTACTS[sid]["dataset_id"]
        m = ev.read(f"dataset_release/52/simulation/{obj}.json")["identification"][
            "elastic"
        ]
        f = OBS["press"][sid]["fit"]
        review = cal.law_review(f, curve, m["E_Pa"])
        assert review == m["corotated_check"]
        if review["full"]:
            full.append(sid)
        if review["points"] < 3:
            assert "mae_mm" not in review
        else:
            assert max(review["load_N"]) <= review["max_solved_N"]
        for j, value in [(1, 0.0), (2, 1e8), (3, -0.1)]:
            broken = deepcopy(curve)
            broken["curve"][-1][j] = value
            with pytest.raises(ValueError):
                cal.law_review(f, broken, m["E_Pa"])
    assert sorted(full) == ["ph_cupcake", "ph_tofu"]


def test_transfer_preserves_reduced_or_axial_modulus():
    for src in ev.read("dataset_release/52/compression_sources.json").values():
        m = {
            "poisson_ratio": {"value": 0.45},
            "young_modulus_kPa": {"value": 30, "p05": 20, "p95": 40},
        }
        original = {}
        cal.transfer_material(m, original, src, {})
        nu = m["poisson_ratio"]["value"]
        for key, old in [("value", 30), ("p05", 20), ("p95", 40)]:
            new = m["young_modulus_kPa"][key]
            if src["hold_reduced"]:
                assert new / (1 - nu**2) == pytest.approx(old / (1 - 0.45**2))
            else:
                assert new == old
