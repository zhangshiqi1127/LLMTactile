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
