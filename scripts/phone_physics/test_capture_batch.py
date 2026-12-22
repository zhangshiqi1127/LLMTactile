"""New-capture checks independent of the private videos."""

import numpy as np
import pytest

from . import capture_batch, press, press_shape
from .friction_video import consensus
from .press_self import loading_suffix
from .press_shell import compliance, fit_window
from .records import write


def test_new_soft_class_does_not_relabel_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(press, "INBOX", tmp_path)
    for name in ["apple", "flexible_unknown"]:
        write(tmp_path / name / "object.json", {"body_type": "soft"})
    assert press.policy("apple")["body"] == "rigid"
    assert press.policy("flexible_unknown") == {"body": "soft", "split": "other"}


def test_flow_consensus_requires_agreement():
    v = np.array([[0.5, np.nan, np.nan], [-1, 1, np.nan], [4, 3, -5], [0.3, 0.4, 0.4]])
    a = consensus(v)
    assert np.isnan(a[:2]).all()
    np.testing.assert_allclose(a[2:], [3, 0.4])


def test_loading_suffix_ignores_jitter_but_discards_repositioning():
    assert loading_suffix([0, 1, 2, 1.7, 3, 4]) == 0
    assert loading_suffix([0, 2, 4, 3, 2, 1.9, 2.1, 4, 5]) == 5


def test_shell_no_holdout_leak():
    grid = np.linspace(1, 3, 9)

    def cycle(start, scale, role="fit"):
        force = np.linspace(start, 4, 80)
        return {"role": role, "xy": np.c_[scale * force + 7, force], "zero_std_N": 0.1}

    train = [cycle(0.2, 2), cycle(1.5, 2.5)]
    g, a, y = fit_window(train + [cycle(0.3, 3, "test")], grid)
    b, c, z = fit_window(train + [cycle(0.3, 5, "test")], grid)
    assert g[0] == 1.75
    np.testing.assert_allclose(b, g)
    np.testing.assert_allclose(c, a)
    assert y[-1] != z[-1]
    with pytest.raises(ValueError):
        fit_window(train + [cycle(2, 2, "test")], grid)


def test_shell_compliance_scaling_and_resolution():
    def response(n=48, scale=1, thickness=0.5):
        return compliance(
            30 * scale,
            46 * scale,
            120 * scale,
            thickness * scale,
            0.36,
            0.3,
            6 * scale,
            n,
        )

    c = response()
    assert 0 < response(thickness=1) < c
    assert response(scale=2) == pytest.approx(c / 2, rel=1e-5)
    assert response(72) == pytest.approx(c, rel=0.08)
    with pytest.raises(ValueError):
        response(thickness=-0.2)


def test_no_duplicate_assets():
    with pytest.raises(ValueError):
        capture_batch.by_name([{"name": "A"}, {"name": "A"}])


def test_mesh_hash_required_for_material():
    row = {"name": "ball", "summary": {"body": "soft"}, "mesh": {"sha256": "a"}}
    with pytest.raises(ValueError):
        capture_batch.material(row, {"sha256": "b"}, 1.0)


def test_press_rotation_is_rigid():
    matrix = press_shape.transform({"rotation_deg": [180, 0, 0]})
    np.testing.assert_allclose(matrix @ np.array([1, 2, 3, 1]), [1, -2, -3, 1])
    assert np.linalg.det(matrix) == pytest.approx(1.0)


def test_single_reversal_cannot_count_as_repeated(monkeypatch):
    monkeypatch.setattr(capture_batch, "friction_fit", lambda _: {})
    monkeypatch.setattr(
        capture_batch,
        "reconcile",
        lambda *args: {
            "evidence": "shifted",
            "adopt": False,
            "groups_used": 0,
            "mu_k_candidate": 0.8,
            "sources": [{"matched_blocks": []}],
            "method": "local",
        },
    )
    pair = {
        "mu": 0.9,
        "group": 1,
        "reject": [],
        "forces": [[0.66, 0, 0.74], [-0.66, 0, 0.74]],
    }
    index = {
        "reciprocal": [pair],
        "primary_pairs": [pair],
        "window_fit": {"travel": {"pairs": []}},
    }
    row = {"name": "test", "episode": 1, "channels": {"index": index}}
    result = capture_batch.slide("test", row, 0.6)
    assert not result["repeat"] and result["groups"] == 1 and result["mu"] == 0.9
    pair["forces"][1][0] = 0.66
    with pytest.raises(ValueError):
        capture_batch.slide("test", row, 0.6)
