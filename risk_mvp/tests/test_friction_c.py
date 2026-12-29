import numpy as np
import pytest
from risk_mvp.frontend import friction_c as C


def test_contact():
    fn = np.ones((5, 2))
    assert C.update(0.7, fn, 0.3 * fn) == 0.7
    assert C.update(0.5, fn, 0.8 * fn) == pytest.approx(0.8)
    assert C.update(0.5, 0.01 * fn, fn) == 0.5
    fn[:, 0] = np.linspace(1, 2, 5)
    assert C.update(0.7, fn, 0.3 * fn) == pytest.approx(0.5)


def test_no_future():
    fn = np.arange(1, 10, dtype=float)[:, None]
    ft = 0.4 * fn
    phase = np.array([0] + [1] * 6 + [2] * 2)
    has = np.ones_like(fn, bool)
    has[6] = False
    r = C.replay(0.8, phase, has, fn, ft)
    assert r["down_tick"] == 4 and r["loss_tick"] == 5
    assert r["corrected"] == pytest.approx(0.6)
    ft[6:] = 100
    ft[0] = 100
    assert C.replay(0.8, phase, has, fn, ft) == r
    has[1] = False
    assert C.replay(0.8, phase, has, fn, ft)["corrected"] == 0.8


def test_archive_alignment(monkeypatch):
    monkeypatch.setattr(C, "replay", lambda *args: {})
    runs = [
        list(C.records(f"{mode}_{split}", dict.fromkeys(_ids(), 0.5)))
        for mode in ("fb", "fb_slip", "fb_finger")
        for split in ("train", "test")
    ]
    assert list(map(len, runs)) == [200, 72, 209, 72, 216, 72]
    assert len({r["object"] for run in runs for r in run}) == 15


def _ids():
    with C.SOURCE.open(encoding="utf-8-sig") as f:
        return [r["id"] for r in C.csv.DictReader(f)]


def test_warning():
    r = dict(
        object="test",
        outcome="lost_hold",
        visual=0.9,
        sim_mu=0.7,
        corrected=0.72,
        frames=8,
        loss_tick=8,
        down_tick=5,
    )
    s = C.summary([r, dict(r, outcome="held", sim_mu=1.0, loss_tick=None)])
    assert s["early_closer"] == s["held_false_down"] == 1
    assert s["lead_ticks"] == [3]
    assert s["lost_over"]["n"] == 1
