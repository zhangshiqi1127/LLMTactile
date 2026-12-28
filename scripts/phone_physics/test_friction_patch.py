"""无需原始视频。检验换向估计、时间检查与发布边界。"""

import copy
import json

import numpy as np
import pytest

from dataset_release.phone_1225 import sliding

from . import friction_patch as patch
from .friction_reciprocal import unit


def passes(mu=0.5, offset=0, ratio=1.8, delay=1.5, groups=6):
    n = unit(np.array([0.3, 0, 1.0]))
    tangent = np.array([n[2], 0, -n[0]])
    return {
        k: [
            [
                (j / 10, np.array([j, 0, 0]), 2, unit(2 * (n + mu * tangent)))
                for j in range(7)
            ],
            [
                (
                    delay + j / 10,
                    np.array([j, offset, 0]),
                    2 * ratio,
                    unit(2 * ratio * (n - mu * tangent)),
                )
                for j in range(4)
            ],
        ]
        for k in range(1, groups + 1)
    }


def channel(pairs, local=None):
    return {
        "reciprocal": pairs,
        "primary_pairs": copy.deepcopy(pairs),
        "window_fit": {"travel": {"pairs": []}},
        "contact_patch": local or {"fit": None},
        "summary": {"zero_audit": {"tail_from_s": None}},
        "saturated_fraction": 0,
    }


def test_normalization_and_one_vote_per_contact():
    rows = patch.match(passes())
    assert len(rows) == 6 and all(r["frames"] == 4 for r in rows)
    assert patch.signed(rows)["values"] == pytest.approx([0.5] * 6)
    for r in rows:
        r.update(mu=0.5, shift=[0.5, 0.5], reject=[], normal_tilt_deg=16.7)
    c = channel(rows)
    fit = patch.estimate(c)
    assert fit["quality"] == "repeat" and fit["groups"] == 6
    assert fit["loo_deg"] < 1e-5
    for r in rows:
        r["shift"][1] = 0.75
    assert patch.estimate(c)["mu"] is None


@pytest.mark.parametrize("kwargs", [{"offset": 4.01}, {"ratio": 2.51}, {"delay": 7}])
def test_no_forced_matches(kwargs):
    assert not patch.match(passes(**kwargs))


def test_weak_projection_requires_signed_agreement_and_robustness():
    rows = patch.match(passes(mu=0.12))
    fit = patch.signed(rows)
    local = {"fit": fit, "checks": [copy.deepcopy(fit) for _ in range(3)]}
    result = patch.estimate(channel([], local))
    assert result["quality"] == "weak" and result["mu"] == pytest.approx(0.12)
    assert result["loo_deg"] is None
    local["checks"][1]["mu"] = 0.21
    assert patch.estimate(channel([], local))["mu"] is None
    local["checks"][1] = fit
    for r in rows[:2]:
        r["forces"].reverse()
    local["fit"] = patch.signed(rows)
    assert local["fit"]["values"][0] == pytest.approx(-0.12)
    assert patch.estimate(channel([], local))["mu"] is None


def test_local_windows_skip_blocked_contact_changes_and_stale_tactile():
    t = np.arange(0, 2, 0.005)
    frames = np.arange(0, 1.95, 1 / 15)
    flow = np.where(frames < 1, 1.0, -1.0)
    data = {
        "t": t,
        "loaded": np.ones(t.size, bool),
        "change": np.ones(t.size, bool),
        "f": np.column_stack((np.sign(1 - t), np.zeros_like(t), np.full_like(t, 2))),
        "baseline": {
            "group_ids": np.ones(t.size, int),
            "overlap": np.zeros_like(t),
            "pressure": np.ones((t.size, 3)),
        },
    }

    def matches():
        return patch.match(patch.samples(data, frames, flow, np.eye(3), 0))

    assert len(matches()) == 1
    data["baseline"]["group_ids"][t >= 1] = 2
    assert not matches()
    data["baseline"]["group_ids"][:] = 1
    data["loaded"][t < 1] = False
    assert not matches()
    data["loaded"][:] = True
    data["change"][:] = False
    assert not matches()


def published():
    def read(name):
        return json.loads((sliding.HERE / name).read_text())

    return read("sliding.json"), read("sources.json")["items"]


def test_explicit_shared_shell_and_old_asset():
    evidence, specs = published()
    index = sliding.assignments(evidence, specs)
    assert len(index) == 33 and len(evidence["results"]) == 30
    assert index["soapbox"] is index["soapbox_empty"]
    assert (
        index["clear_water_bottle_half"]
        is index["clear_water_bottle_full"]
        is index["clear_water_bottle_empty"]
    )
    assert all(k not in index for k in specs if specs[k].get("previous"))
    for name in index:
        prop = json.loads((sliding.HERE / name / "genesis.json").read_text())[
            "identification"
        ]["contact_index"]
        selected = sliding.contact_fit(
            prop["prior"], index[name], name, evidence["dataset"]
        )
        assert selected == prop
        if index[name].get("shared_with"):
            assert not prop["measured_on_this_specimen"]


def test_reject_duplicate_contact_unknown_alias_and_altered_fit():
    evidence, specs = published()
    row = evidence["results"][0]
    row["shared_with"] = ["soapbox"]
    with pytest.raises(ValueError):
        sliding.assignments(evidence, specs)
    del row["shared_with"]
    row["pairs"].append(row["pairs"][0])
    with pytest.raises(ValueError, match="重复"):
        sliding.assignments(evidence, specs)
    row["pairs"].pop()
    row["fit"]["mu"] += 0.1
    with pytest.raises(ValueError, match="数值"):
        sliding.assignments(evidence, specs)


def test_supplement_has_independent_dataset_and_episode():
    evidence, specs = published()
    index = sliding.assignments(evidence, specs)
    cup = index["soft_cup"]
    assert (cup["dataset"], cup["episode"]) == ("1228_friction", 1)
    assert index["mooncake_box"]["episode"] == cup["episode"]
    assert "bath_sponge" not in index
    cup["dataset"] = evidence["dataset"]
    with pytest.raises(ValueError):
        sliding.assignments(evidence, specs)


def test_rebuild_friction_supplement_requires_matching_record():
    evidence, specs = published()
    base = copy.deepcopy(evidence)
    slot = specs["soft_cup"]["friction_slot"]
    cup = base["results"][slot - 1]
    ds = cup.pop("dataset")
    extra = {
        "dataset": ds,
        "hashes": base.pop("additional_hashes")[ds],
        "finger": "index",
        "calibrated": False,
        "results": [cup],
    }
    base["results"][slot - 1] = {"name": "bath_sponge", "episode": slot}
    assert sliding.combine([base, extra], specs) == evidence
    assert base["results"][slot - 1]["name"] == "bath_sponge"
    cup["name"] = "new_13"
    with pytest.raises(ValueError, match="补录编号"):
        sliding.combine([base, extra], specs)
