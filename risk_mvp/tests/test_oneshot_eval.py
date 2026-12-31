"""只用合成触觉和位姿测试 One-shot 执行接口，不启动仿真或模型。"""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import oneshot_eval as O


def plan(mode, force):
    return dict(
        finger_set=mode,
        offset=[0, 0, 0.1],
        quat=[1, 0, 0, 0],
        forces=dict.fromkeys(O.H.L.FINGER_SETS[mode]["fingers"], force),
    )


def test_partial_batch_and_staged_lift(monkeypatch, tmp_path):
    n = O.L.N
    seed = O.L.SEEDS["test"]
    lays = [dict(layout=i, yaw_deg=i, mass_factor=1.0, mu=0.7, threshold_N=5.0) for i in range(n)]
    poses = np.tile([0.0, 0.0, O.scene.TABLE_TOP_Z + 0.03], (n, 1))
    steps = []
    sc = NS(
        mass_kg=0.1,
        info={"mesh": NS(vertices=[[0.0, 0.0, 0.0]])},
        scene=NS(destroy=Mock()),
        wrist_pose=lambda: (poses, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))),
        object_pose=lambda: (poses, np.tile(np.eye(3), (n, 1, 1))),
        ik=lambda: (np.ones((n, 6)), None),
        step=lambda cmd, ticks: steps.append(cmd[0, 0]),
    )

    def init(self, oid, layouts, **kw):
        assert kw == dict(backend="gpu", hold="plan", damage=True, trace=True)
        self.sc, self.lays, self.centers, self.hull = sc, layouts, poses, np.eye(3)
        self.hold, self.damage, self.trace, self.traces = "plan", True, True, {}

    def episode(sc, *args, fingers, targets, on_tick, on_phase_end, **kw):
        assert O.GE.PHASE_TICKS["lift"] == 120
        sc.target = np.zeros((n, 18))
        sc.ik()
        contacts = {k: dict(fn=v, tangential=v * 0, has=v > 0) for k, v in targets.items()}
        on_phase_end("close")
        for phase in ("lift", "hold"):
            for _ in range(120):
                on_tick(contacts, phase, None)
                sc.step(np.ones((n, 18)))
            on_phase_end(phase)
        row = dict(lift_m=0.05, pre_touch=False, hold_contact_frac=dict.fromkeys(fingers, 1.0))
        return [row] * n, {}

    monkeypatch.setattr(O.L.A.P, "require_5090", lambda: None)
    monkeypatch.setattr(O.L.A.C, "install_sustained", lambda: None)
    monkeypatch.setattr(O.L.K, "read", lambda path: {})
    monkeypatch.setattr(O.data, "split", lambda: dict(train=[], test=["x"]))
    monkeypatch.setattr(O.data, "catalog", lambda: {"x": dict(mu=0.7)})
    monkeypatch.setattr(O.data, "scene_assets", lambda root, items: nullcontext())
    monkeypatch.setattr(O.data, "layouts", lambda fn, items: lambda *a: lays)
    monkeypatch.setattr(O.L.J.T, "check_scene", lambda *a: None)
    monkeypatch.setattr(O.L.monitor, "contact_flags", lambda sc: (np.zeros(n, bool), {"thumb": np.ones(n)}))
    monkeypatch.setattr(O.H.SimRunner, "__init__", init)
    monkeypatch.setattr(O.GE, "run_grasp_episode", episode)
    fake = NS(hull=np.eye(3), centers=poses)
    digest = O.L.W.digest(O.H.first_observations("x", lays, fake, seed))
    plans = [None] * n
    plans[2], plans[19] = plan("pinch", 6.0), plan("tripod", 1.25)
    rows = O.simulate("x", seed, tmp_path, digest, plans)
    assert [r["layout"] for r in rows] == list(range(n))
    assert sum(r["first"] == "invalid_plan" for r in rows) == n - 2
    assert rows[0]["hold_check"] is rows[0]["mean_hold_N"] is None and not rows[0]["attempts"]
    assert rows[2]["first"] == "broke" and rows[2]["attempts"][0]["threshold_N"] == 5.0
    assert rows[2]["attempts"][0]["forces_used"]["thumb"] == 6.0
    assert rows[19]["mean_hold_N"] == 1.25 and rows[19]["first"] == "held"
    assert all(rows[i]["hold_check"]["frames"] == 120 for i in (2, 19))
    assert len(steps) == 480 and steps[29] == steps[59] == steps[269] == pytest.approx(0.1)
    sc.scene.destroy.assert_called_once()
    with np.load(tmp_path / "signals.npz") as signals:
        assert sorted(signals["layout"]) == [2, 19]
        assert signals["phase"].shape == (2, 240)


def test_no_valid_and_reject_mismatch(tmp_path):
    runner = NS(
        lays=[dict(layout=0, yaw_deg=17.0, mass_factor=1.0, mu=0.5)],
        hull=np.eye(3),
        centers=np.zeros((1, 3)),
        run=Mock(),
    )
    digest = O.L.W.digest(O.H.first_observations("x", runner.lays, runner, 0))
    with pytest.raises(ValueError, match="观测"):
        O._evaluate("x", 0, tmp_path, runner, "changed", [None])
    with pytest.raises(ValueError, match="目标力"):
        O._evaluate("x", 0, tmp_path, runner, digest, [plan("pinch", 26.0)])
    (row,) = O._evaluate("x", 0, tmp_path, runner, digest, [None])
    assert row["first"] == "invalid_plan" and row["n_attempts"] == 0
    runner.run.assert_not_called()
    assert not (tmp_path / "signals.npz").exists()
