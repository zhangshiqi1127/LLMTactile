"""仅用静态向量和回调替身，检查接触诊断不增加仿真动作。"""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from risk_mvp.frontend import hundred_f_jobs as F
from risk_mvp.frontend.hundred_g_contacts import local_pairs, record_contacts


def test_same_side_is_diagnostic_only():
    def contact(x, y, nx, ny):
        return dict(point=[x, y, 0.01], normal_in=[nx, ny, 0.0], fn=1.0)

    inner = contact(0.04, 0.0, 1.0, 0.0)
    outer = contact(0.045, 0.005, -1.0, 0.0)
    assert local_pairs(dict(index=outer, thumb=inner)) == ["thumb:index"]
    assert not local_pairs(dict(thumb=inner, index=contact(-0.04, 0.0, -1.0, 0.0)))
    assert not local_pairs(dict(thumb=inner, index=contact(0.05, 0.0, 1.0, 0.0)))
    assert not local_pairs(dict(thumb=inner, index=contact(0.05, 0.0, 0.0, 1.0)))
    assert not local_pairs(dict(thumb=inner, index=contact(0.0, 0.0, -1.0, 0.0)))
    assert not local_pairs({})


def test_phase_end_only_active_pressing_fingers(monkeypatch):
    pos = np.array([[0.2, -0.25, 0.6], [0.4, 0.5, 0.7]])
    rot = np.stack([np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.eye(3)])
    original = Mock()
    sc = NS(object_pose=Mock(return_value=(pos, rot)), finger_contacts=Mock())

    def run(plans, on_phase_end):
        for i, fs in enumerate(("pinch", "tripod")):
            for phase in ("approach", "descend", "correct", "close", "lift", "hold"):

                def force(f):
                    return dict(
                        point=pos + [0.0, 0.04, 0.01],
                        normal=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
                        fn=np.full(2, 0.05 if phase == "hold" else 1.0),
                        has=np.full(2, not (f == "middle" and phase == "lift")),
                    )

                sc.finger_contacts.return_value = {f: force(f) for f in ("thumb", "index", "middle")}
                on_phase_end(fs, [i], phase)
        return "unchanged"

    runner = NS(sc=sc, run=Mock(side_effect=run))
    saved = runner.run

    def evaluate(oid, policy, lays, r, seed):
        plans = {0: {}, 1: {"press": ["thumb", "middle"]}}
        assert r.run(plans, on_phase_end=original) == "unchanged"
        return [dict(layout=1, first="held"), dict(layout=0, first="lost_lift")]

    monkeypatch.setattr(F, "_evaluate_object", evaluate)
    with record_contacts():
        rows = F._evaluate_object("sample", None, [dict(layout=0), dict(layout=1)], runner, 1)
    assert runner.run is saved and F._evaluate_object is evaluate
    assert saved.call_count == 1 and original.call_count == 12
    assert sc.finger_contacts.call_count == sc.object_pose.call_count == 6
    a, b = rows[1]["contacts"], rows[0]["contacts"]
    assert set(a) == set(b) == {"close", "lift", "hold"}
    assert set(a["close"]) == {"thumb", "index"}
    assert set(b["close"]) == {"thumb", "middle"}
    assert set(b["lift"]) == {"thumb"} and not a["hold"] and not b["hold"]
    np.testing.assert_allclose(a["close"]["thumb"]["point"], [0.04, 0.0, 0.01])
    np.testing.assert_allclose(a["close"]["thumb"]["normal_in"], [1.0, 0.0, 0.0])
    assert rows[0]["first"] == "held" and rows[1]["first"] == "lost_lift"
