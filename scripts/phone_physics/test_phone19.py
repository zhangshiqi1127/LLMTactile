"""Checks for grouped sliding, sensor gaps and pressing a changed specimen."""

import numpy as np
import pytest

from .friction import read_audit
from .friction_windows import match, unit
from .phone19 import friction_fit
from .press_shared import identify


def test_only_brief_documented_gaps_allowed_in_object_press():
    ts = np.arange(300) * 5_000_000
    info = {"failed_reads": 1, "failed_read_monotonic_ns": np.array([51_000_000])}
    assert read_audit(info, ts, object_press=True)["failed_reads"] == 1
    with pytest.raises(ValueError):
        read_audit(info, ts)
    for invalid in (ts[:50], np.delete(ts, slice(9, 17))):
        with pytest.raises(ValueError):
            read_audit(info, invalid, object_press=True)
    with pytest.raises(ValueError):
        read_audit({"failed_reads": 1}, ts, object_press=True)


def test_tilted_common_normal_unequal_load_and_no_pass_reuse():
    a = 0.12
    n = np.array([0, np.sin(a), np.cos(a)])
    tangent = np.array([0, np.cos(a), -np.sin(a)])

    def window(s):
        return {
            "t": 4.0 + s,
            "group": 1,
            "load": 7 + s,
            "cop": np.array([0, s, 0]),
            "u": np.tile(unit(n + s * 0.64 * tangent), (3, 1)),
        }

    f, r = window(1), window(-1)
    pairs = match([[f, f], [f]], [[r, r]])
    assert len(pairs) == 1 and pairs[0]["mu"] == pytest.approx(0.64)
    assert not match([[f]], [[f]])
    assert not match([[f]], [[{**r, "load": 1}]])
    assert not match([[f]], [[{**r, "cop": np.array([9, 0, 0])}]])


def estimate(data, groups=()):
    win = {
        "strokes": [[{"ratio": 0.26}], [{"ratio": 0.70}]],
        "pairs": data,
        "groups": groups,
    }
    return friction_fit(
        [("foo", {"episode": 1, "channels": {"index": {"window_fit": win}}})]
    )


def test_diagnostics_do_not_turn_into_calibrated_values():
    assert estimate([])["mu_k_candidate"] is None
    assert estimate([], [{"mu": 0.45}] * 5)["evidence"] == "shifted"
    pairs = [{"mu": 0.51, "shift_mu": [0.5, 0.52], "groups": [i, i]} for i in [1, 2, 3]]
    assert estimate(pairs)["evidence"] == "repeat"
    assert estimate(pairs)["mu_static"] is None
    assert estimate(pairs + [dict(pairs[0], groups=[1, 2])])["matched_blocks"] == 2
    pairs[0]["shift_mu"] = [0.9, 0.51]
    assert estimate(pairs)["evidence"] == "limited"


def test_changed_state_and_failed_sensitivity_are_reported(monkeypatch):
    from . import press_fem, press_shared
    from .test_press_shared import example

    row = example("sample", "soft")
    row["cycles"].insert(1, row["cycles"][0].copy())
    row.update(
        model={
            "curve": [[0.5, 5.0], [10.0, 100.0], [15.0, 150.0]],
            "nu": 0.3,
            "radius_mm": 9,
        },
        permanent_set_suspected=True,
        issues=[],
    )

    def fail(*a, **k):
        raise ValueError("curve")

    monkeypatch.setattr(press_fem, "template", fail)
    monkeypatch.setattr(press_shared, "geometry", lambda name: (None, None))
    identify(row, press_shared.build_reference([]), {})
    v = row["indentation"]
    assert len(v["failed_nu_sensitivity"]) == 2
    assert row["summary"]["E_status"] == "history_dependent"
    assert row["summary"]["E_candidate_Pa"] > 0
    assert "single_E_Pa" not in v["cycle_travel"][-1]


def test_new_soft_unsplit_leaves_training_split_fixed():
    from risk_mvp.frontend.phone15 import PHONE19_SOFT_IDS, SOFT_IDS, deformable_ids

    from .press import policy

    assert policy("tofu") == {"body": "soft", "split": "other"}
    assert set(PHONE19_SOFT_IDS) == set(SOFT_IDS) | {"ph_tofu"}
    assert "ph_tofu" not in SOFT_IDS
    assert deformable_ids({"ph_tofu": {}, "ph_apple": {}}) == {"ph_tofu"}


def reciprocal_pair(mu, k, tilted=0.45):
    # A tilted interface can give both strokes the same sign in sensor x.
    n = np.array([np.sin(tilted), 0, np.cos(tilted)])
    tangent = np.array([np.cos(tilted), 0, -np.sin(tilted)])
    return {
        "mu": mu,
        "group": k,
        "forces": [unit(n + mu * tangent), unit(n - mu * tangent)],
        "reject": [],
    }


def test_reciprocal_holdout_uses_only_other_groups():
    from .friction_reciprocal import evaluate

    rows = [reciprocal_pair(mu, i) for i, mu in enumerate([0.32, 0.32, 0.32, 0.32])]
    assert all(p[0] > 0 for p in rows[0]["forces"])
    q = evaluate(rows, 0.6)
    assert q["status"] == "repeat" and q["mu"] == pytest.approx(0.32)
    assert q["median_angle_deg"] < 1e-4 < q["reference_angle_deg"]
    assert evaluate(rows[:2], 0.6)["status"] == "limited"
    for k in (0, 1):
        rows[k]["reject"] = ["时间敏感"]
    assert evaluate(rows, 0.6)["n"] == 2


def test_directional_conflict_and_provisional_pair():
    from .friction_reciprocal import reconcile

    def batch(key, mus):
        rows = [reciprocal_pair(mu, k) for k, mu in enumerate(mus)]
        return (key, {"episode": 1, "channels": {"index": {"reciprocal": rows}}})

    a = batch("a", [0.30, 0.31, 0.32])
    b = batch("b", [0.9, 0.95])
    raw = estimate([])
    assert reconcile(raw, [b], 0.5)["evidence"] == "two"
    assert reconcile(raw, [b], 0.5)["adopt"]
    q = reconcile(raw, [a, b], 0.5)
    assert q["evidence"] == "conflict" and not q["adopt"]
    assert q["mu_k_candidate"] is None
    assert not reconcile(raw, [batch("c", [0.5] * 5)], 0.5)["adopt"]


def test_reciprocal_detects_direction_change_without_same_patch():
    from .friction_fit import series
    from .friction_reciprocal import observe

    t = np.arange(0, 6, 0.005)
    ft = t[::13]
    flow = np.zeros_like(ft)
    force = np.zeros((len(t), 3))
    raw = np.zeros((len(t), 120, 3))
    axes = np.tile([0.0, 0.0, 1.0], (len(t), 1))
    for sign, start, cell in [(1, 1, 4), (-1, 2.4, 100)]:
        f = (t >= start) & (t < start + 1.4)
        raw[f, cell : cell + 4, 2] = 2
        force[f, 2] = np.linspace(1.5, 2, f.sum())
        force[f, 0] = sign * 0.38 * force[f, 2]
        flow[(ft >= start + 0.2) & (ft < start + 1.2)] = sign * 1.2
    data = series(t, force, raw, axes, [0.0, 6.0])
    rows = observe(data, ft, flow)
    assert len(rows) == 1 and not rows[0]["reject"]
    assert rows[0]["mu"] == pytest.approx(0.38)
    data["f"][:, 0] = abs(data["f"][:, 0])
    assert observe(data, ft, flow)[0]["reject"]
    data["saturated"][:] = True
    assert not observe(data, ft, flow)


def test_reference_advantage_can_be_unstable_to_deleting_a_group():
    from .friction_reciprocal import reconcile

    def check(mus, ref):
        r = [reciprocal_pair(v, k, 0.10) for k, v in enumerate(mus)]
        return reconcile(
            estimate([]),
            [("case", {"episode": 1, "channels": {"index": {"reciprocal": r}}})],
            ref,
        )

    result = check([0.38, 0.39, 0.42, 0.43, 0.44], 0.40)
    q = result["direction_checks"][0]
    assert q["median_angle_deg"] > q["reference_angle_deg"]
    assert min(q["delete_one_gap_deg"]) < 0 < max(q["delete_one_gap_deg"])
    assert result["near_tie"] and result["adopt"]
    assert not check([0.38, 0.39, 0.42, 0.43, 0.44], 0.75)["near_tie"]
    wrong = [reciprocal_pair(0.60, k, 0.10) for k in range(5)]
    for r in wrong:
        r["mu"] = 0.8
    result = reconcile(
        estimate([]),
        [("case", {"episode": 1, "channels": {"index": {"reciprocal": wrong}}})],
        0.6,
    )
    assert not result["near_tie"] and not result["adopt"]


def test_travel_must_beat_both_on_same_target_and_cannot_promote_gaps():
    from .friction_reciprocal import reconcile

    # Change only the training ratios. Standard observations are the target.
    original = [reciprocal_pair(0.70, k, 0) for k in range(5)]
    weighted = [dict(r, min_support=0.91, cop_gap_mm=2.0) for r in original]
    for r, mu in zip(original, [0.40, 0.45, 0.60, 0.86, 0.90], strict=True):
        r["mu"] = mu

    def run():
        channel = {
            "reciprocal": original,
            "window_fit": {"travel": {"pairs": weighted}},
        }
        return reconcile(
            estimate([]),
            [("case", {"episode": 1, "channels": {"index": channel}})],
            0.35,
        )

    q = run()
    assert q["evidence"] == "weighted" and q["adopt"]
    test = q["direction_checks"][0]["travel"]["same_target"]
    assert test["weighted_deg"] < 0.001 < test["standard_deg"] < test["reference_deg"]
    weighted[0]["min_support"] = 0.55
    assert run()["evidence"] == "exploratory" and not run()["adopt"]
    weighted[0]["min_support"] = 0.85
    weighted[0]["group"] = 11
    assert not run()["adopt"]
    weighted[0]["group"] = 0
    for r in weighted:
        r["mu"] = 1.0
    assert not run()["adopt"]


def test_travel_weights_contact_grouping_and_single_direction_limit():
    from .friction_fit import series
    from .friction_reciprocal import travel_check, travel_observations

    t = np.arange(0, 15, 0.005)
    ft = t[::10]
    force = np.zeros((len(t), 3))
    raw = np.zeros((len(t), 120, 3))
    xyz = np.zeros((120, 3))
    xyz[80:84, 0] = 8.5
    flow = np.zeros(len(ft))
    for start in (1, 5, 9):
        for sign, offset, cell in ((1, 0, 4), (-1, 1.4, 80)):
            a = start + offset
            ix = (t >= a) & (t < a + 1.4)
            raw[ix, cell : cell + 4, 2] = 2
            force[ix, 2] = np.linspace(2, 3, ix.sum())
            force[ix, 0] = sign * force[ix, 2] * np.where(t[ix] < a + 0.7, 0.3, 0.7)
            move = (ft >= a + 0.2) & (ft < a + 1.2)
            flow[move] = sign * np.where(ft[move] < a + 0.7, 0.4, 2)
    axes = np.tile([0.0, 0.0, 1.0], (len(t), 1))
    d = series(t, force, raw, axes, [0.0, 15.0])
    w = travel_observations(d, ft, flow, xyz)
    assert len(w["pairs"]) == 3
    assert all(
        0.60 < r["mu"] < 0.70 and r["cop_gap_mm"] == pytest.approx(8.5)
        for r in w["pairs"]
    )
    d["f"][:, 0] = np.abs(d["f"][:, 0])
    w = travel_observations(d, ft, flow, xyz)
    q = travel_check({"reciprocal": [], "window_fit": {"travel": w}}, 0.4)
    assert q["n"] == 0 and q["mu"] is None and len(q["one_way"]) == 2
    d["saturated"][:] = True
    assert not travel_observations(d, ft, flow, xyz)["strokes"]


def test_contact_profile_keeps_random_layout_and_loads_reviewed_ranges():
    from risk_mvp.frontend.phone15 import MANIFEST, asset_layouts, phone_objects

    objects = phone_objects(include_unsplit=True)
    assert objects["ph_crisps"]["damage_N"] == [0.2, 1.0]
    assert objects["ph_cupcake_box"]["damage_N"] == [0.4, 1.5]
    assert objects["ph_chip_tube"]["damage_N"] == [10, 55]
    original = [{"mu": 0.78, "mass_factor": 0.92, "threshold_N": 0.50}]
    fixed = asset_layouts(lambda oid, n, seed: original, objects, MANIFEST)
    assert fixed("ph_crisps", 1, 0) == [dict(original[0], mu=pytest.approx(0.6379375))]
    assert fixed("ph_kiwifruit", 1, 0)[0]["mu"] == 0.62
    assert fixed("other", 1, 0) == original and original[0]["mu"] == 0.78


def test_damage_review_does_not_sum_or_mix_fingers():
    from types import SimpleNamespace

    from .damage_review import window

    e = SimpleNamespace(
        t=np.arange(6), touch=np.zeros((6, 5, 3)), saturated=np.zeros((6, 5), bool)
    )
    e.touch[1:5, 0, 2] = [2, 0, 2, 0]
    e.touch[1:5, 1, 2] = [0.2, 1, 0.2, 1]
    e.touch[5, 0, 2] = 7
    row = window(e, 1, 4)
    assert row["peak_N"] == 2 and row["three_frame_N"] == 0.2
    with pytest.raises(ValueError):
        window(e, 0, 1)


def test_chip_review_cannot_transfer_to_another_record():
    from .phone19 import reviewed_friction

    ds = "1221_friction_index_1"
    f = {
        "evidence": "exploratory",
        "method": "travel",
        "adopt": False,
        "best_dataset": ds,
        "groups_used": 3,
        "mu_k_candidate": 0.638,
    }
    r = {"episode": 12, "name": "Crisps", "sha256": {}}
    assert not reviewed_friction(f, [(ds, r)])["adopt"]
