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
