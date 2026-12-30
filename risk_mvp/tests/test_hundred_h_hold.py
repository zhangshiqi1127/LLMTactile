"""以合成位姿和替身回调检查 H 的两秒判据，不运行仿真和抓姿。"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from risk_mvp import scene
from risk_mvp.frontend import hundred_f_jobs as F, hundred_h_hold as H
from risk_mvp.frontend.hundred_g_contacts import record_contacts


def raw_contacts(a, b, force, valid):
    force = np.asarray(force, dtype=float)
    normals = np.zeros((*force.shape, 3))
    normals[..., 0] = 1
    return dict(
        link_a=np.asarray(a),
        link_b=np.asarray(b),
        valid_mask=np.asarray(valid),
        normal=normals,
        force_a=force[..., None] * normals,
    )


def test_contact_flags_only_object_and_direct_support():
    raw = raw_contacts(
        [[1, 9, 9], [9, 3, 9], [7, 9, 8]],
        [[3, 3, 1], [1, 9, 3], [9, 5, 3]],
        [[2, 1, 4], [1, -0.04, 0.03], [1, 0.05, 2]],
        [[1, 1, 0], [1, 1, 1], [1, 1, 1]],
    )
    sc = NS(
        obj_link=9,
        obj=NS(get_contacts=lambda **kw: raw),
        table_links=(1, 2),
        stand=[NS(link_start=7, link_end=8)],
        finger_link={"thumb": NS(idx=3), "index": NS(idx=5)},
    )
    support, fingers = H.contact_flags(sc)
    assert support.tolist() == [False, True, True]
    np.testing.assert_allclose(fingers["thumb"], [1, 0.07, 0])


def test_lowest_point_rotates_with_object(monkeypatch):
    sc = NS(
        object_pose=lambda: (
            np.array([[0.0, 0.0, scene.TABLE_TOP_Z + 0.05]]),
            np.array([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]]),
        ),
        wrist_pose=lambda: (np.zeros((1, 3)), None),
    )
    monkeypatch.setattr(H, "contact_flags", lambda sc: ([False], {"index": [0.05]}))
    state = H.snapshot(sc, np.array([[0.052, 0.0, 0.0], [0.0, 0.0, -0.008]]), [0])[0]
    assert state["clearance_mm"] == pytest.approx(-2)
    assert not state["grip"]


def test_start_final_frame_and_interior_disqualify():
    frame = dict(
        center_m=[0.0, 0.0, 0.26],
        wrist_m=[0.0, 0.0, 0.38],
        rotation=np.eye(3).tolist(),
        clearance_mm=0.1,
        grip=True,
        support=False,
    )
    assert H.summarize(frame, frame, [frame] * 120)["held"]
    for change in ({"grip": False}, {"support": True}, {"clearance_mm": 0.0}):
        bad = dict(frame, **change)
        assert not H.summarize(frame, bad, [frame] * 120)["held"]
        for i in (0, 33, 119):
            trace = [frame] * 120
            trace[i] = bad
            assert not H.summarize(frame, frame, trace)["held"]
    with pytest.raises(ValueError):
        H.summarize(frame, frame, [frame] * 119)


def test_same_run_phase_groups_and_g_contacts(monkeypatch):
    state = NS(group=0, step_count=0, n=0)

    def step(target):
        state.step_count += 1
        state.n += 1

    def poses():
        p = np.tile([0.0, 0.0, scene.TABLE_TOP_Z + 0.01], (2, 1))
        # 保持首尾中心上升仅 20 mm，旧结果仍原样保留。
        if state.n >= 1:
            p[:, 2] += 0.02
        return p, np.tile(np.eye(3), (2, 1, 1))

    def contacts(**kw):
        # 第一组手指可切换；第二组最后一帧重新碰桌。
        finger = 3 if state.n <= 60 else 5
        touching = state.group == 1 and state.n == 121
        return raw_contacts([[9, 9]] * 2, [[finger, 1]] * 2, [[1.0, 1.0]] * 2, [[True, touching]] * 2)

    data = dict(point=np.ones((2, 3)), normal=np.ones((2, 3)), fn=np.ones(2), has=[True, True])
    sc = NS(
        obj_link=9,
        obj=NS(get_contacts=contacts),
        table_links=(1, 2),
        finger_link={"thumb": NS(idx=3), "index": NS(idx=5)},
        step=step,
        object_pose=poses,
        finger_contacts=lambda: {"thumb": data, "index": data},
        wrist_pose=lambda: (np.tile([0.0, 0.0, 0.41 if state.n else 0.36], (2, 1)), None),
        info={"mesh": NS(vertices=[[0.0, 0.0, -0.01], [0.0, 0.0, 0.01]])},
    )

    def run(plans, on_phase_end):
        for group in (0, 1):
            state.group, state.n = group, 0
            on_phase_end("pinch", [group], "close")
            sc.step(None)
            on_phase_end("pinch", [group], "lift")
            for _ in range(120):
                sc.step(None)
            on_phase_end("pinch", [group], "hold")

    def evaluate(oid, policy, lays, runner, seed):
        runner.run({0: {}, 1: {}})
        return [dict(layout=e, first="no_lift", final="no_lift") for e in (1, 0)]

    runner = NS(sc=sc, run=run)
    monkeypatch.setattr(F, "_evaluate_object", evaluate)
    with record_contacts(), H.record_hold():
        rows = F._evaluate_object("test", None, [{"layout": 0}, {"layout": 1}], runner, 0)
    assert state.step_count == 242
    assert sc.step is step and runner.run is run and F._evaluate_object is evaluate
    assert all(row["first"] == row["final"] == "no_lift" for row in rows)
    assert all(set(row["contacts"]) == {"close", "lift", "hold"} for row in rows)
    fail, ok = (row["hold_check"] for row in rows)
    assert not fail["held"] and fail["support_frames"] == 1
    assert ok["held"] and ok["grip_lost_frames"] == 0 and ok["frames"] == len(ok["trace"]) == 120
    assert ok["wrist_lift_mm"] == pytest.approx(50)
    assert ok["center_lift_mm"] == pytest.approx(20)
    assert ok["min_clearance_mm"] == pytest.approx(20)
    assert ok["trace"][0]["fingers"] == ["thumb"] and ok["trace"][-1]["fingers"] == ["index"]
