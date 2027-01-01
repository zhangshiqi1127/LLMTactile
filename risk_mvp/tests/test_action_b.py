"""离线核对动作队列、摆放方向和五指计分。外部服务及仿真均使用替身。"""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import action_b as B
from risk_mvp.tests.test_action_a import Scene, card, response


def test_reset_requires_actual_orientation():
    sc = Scene(0.1)
    sc.object_pose = lambda: (sc.centers, np.tile(np.eye(3), (3, 1, 1)))
    centers = np.zeros((3, 3))
    with pytest.raises(ValueError, match="朝向"):
        B.A.drive(sc, [dict(yaw_deg=90)] * 3, centers, centers, [(np.zeros((4, 19)), None)] * 3, Mock())
    assert sc.calls == 0 and not sc.history


def test_five_finger_recording_and_partial_ik(tmp_path):
    sc = Scene(0.1)
    tips = list(B.A.FINGERS.values())
    sc.robot.get_link = lambda n: SimpleNamespace(idx=tips.index(n))
    sc.info["mesh"].convex_hull = sc.info["mesh"]
    sc.obj_link, sc.table_links = 8, (5, 7)
    sc.obj = SimpleNamespace(
        get_contacts=lambda **kw: dict(
            link_a=np.full((3, 1), 8),
            link_b=np.full((3, 1), tips.index(B.A.FINGERS["pinky"])),
            valid_mask=np.ones((3, 1)),
            force_a=np.full((3, 1, 3), -1.0),
            normal=np.ones((3, 1, 3)),
        )
    )
    poses = B.action.decode(response())
    centers = np.tile([-0.5, -0.1, 0.25], (3, 1))
    lays = [dict(yaw_deg=270.72, mu=0.5, mass_factor=1.0, threshold_N=2.0)] * 3
    rows, raw = B.execute(
        sc, lays, centers, centers, [(poses, None), (poses, None), (None, "invalid")], folder=tmp_path
    )
    scores = B.score(rows, lays, **raw)
    assert raw["forces"].shape == (540, 3, 5) and raw["gap"].shape == (121, 3)
    assert [s["ticks"] for s in scores] == [540, 120, 0]
    assert [s["damaged"] for s in scores] == [True, True, False]
    assert [s["held"] for s in scores] == [True, False, False]
    assert [r["status"] for r in rows] == ["complete", "ik", "invalid"]
    assert not any(s["safe"] for s in scores)
    assert not raw["forces"][120:, 1:].any()
    with np.load(tmp_path / "lift.npz") as lift:
        assert np.all(lift["layout"] == 0)
        np.testing.assert_array_equal(lift["force_index"], np.arange(300, 420))
        np.testing.assert_array_equal(lift["forces"], raw["forces"][300:420, 0])
    raw["forces"][:] = 0.2
    assert B.score(rows, lays, **raw)[0]["safe"]
    raw["support"][-1, 0] = True
    assert B.score(rows, lays, **raw)[0]["lost_hold"]
    raw["support"][0, 0] = True
    assert not B.score(rows, lays, **raw)[0]["lost_hold"]


@pytest.fixture
def offline(tmp_path, monkeypatch):
    l = tmp_path / "L"
    monkeypatch.setattr(B.L, "ROOT", l)
    monkeypatch.setattr(B.L, "SOURCE", tmp_path / "D")
    monkeypatch.setattr(B, "ROOT", tmp_path / "B")
    monkeypatch.setattr(B.D.P, "require_5090", lambda: "test")
    monkeypatch.setattr(B.A, "client_flags", lambda: set())
    monkeypatch.setattr(B.scene, "build", Mock())
    monkeypatch.setattr(B.scene, "build_platform", Mock())
    monkeypatch.setattr(B.torch.cuda, "mem_get_info", lambda d: (21 * 2**30, 32 * 2**30))
    monkeypatch.setattr(B, "ProcessPoolExecutor", lambda workers, mp_context: ThreadPoolExecutor(workers))
    monkeypatch.setenv("ACTION_B_REQUESTS", "4")
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    image = tmp_path / "input"
    image.write_bytes(b"stub")
    digest = B.K.digest(image)
    items = B.data.catalog()
    B.save(l / "protocol.json", {})
    B.save(B.L.SOURCE / "protocol.json", dict(stand=B.K.digest(B.D.egg_stand.BASE)))
    B.save(l / "prepare.json", {o: dict(mesh=digest) for o in items})
    monkeypatch.setattr(B.D, "mesh_path", lambda root, o: image)
    monkeypatch.setattr(
        B.inputs,
        "views",
        lambda ids: (
            {o: dict(card(), name=o) for o in ids},
            dict.fromkeys(ids, digest),
            dict.fromkeys(ids, image),
        ),
    )
    for group, ids in B.data.split().items():
        for oid in ids:
            path = B.L.plan_path(oid, B.L.SEEDS[group])
            B.save(path, dict(key=oid))
            B.save(path.with_name("verified.json"), oid)

    def observe(o, item, mesh, n, seed):
        return (
            [dict(layout=i, threshold_N=3.0) for i in range(n)],
            [dict(points=np.eye(3), center=[i * 0.01, 0.1, 0.3], height=0.01) for i in range(n)],
        )

    def simulate(oid, lays, obs, decisions, *, source, seed, evaluate):
        assert source == B.L.SOURCE and seed == 8002 and len(decisions) == 24
        assert all(d[0] is None for d in decisions)
        rows = [dict(layout=i, steps=0, status="invalid") for i in range(24)]
        return rows, dict(
            forces=np.empty((0, 24, 5)), gap=np.empty((0, 24)), support=np.empty((0, 24), bool)
        )

    monkeypatch.setattr(B.inputs, "observations", Mock(side_effect=observe))
    monkeypatch.setattr(B.A.V.S, "ask_json", Mock(return_value="invalid"))
    monkeypatch.setattr(B.A, "simulate", Mock(side_effect=simulate))


def test_last_input_mismatch_blocks_every_request(offline):
    last = B.data.split()["test"][-1]
    B.save(B.L.plan_path(last, B.SEED).with_name("verified.json"), "wrong")
    with pytest.raises(ValueError, match="原执行"):
        B.run()
    B.A.V.S.ask_json.assert_not_called()
    B.scene.build.assert_not_called()
    B.A.simulate.assert_not_called()


def test_check_only_and_scope(offline):
    B.run(check_only=True)
    assert B.inputs.observations.call_count == 98
    B.A.V.S.ask_json.assert_not_called()
    B.scene.build.assert_not_called()
    assert not (B.ROOT / "protocol.json").exists()
    with pytest.raises(ValueError, match="只允许"):
        B.worker(B.data.split()["train"][0], [0] * 24, [0] * 24, [0] * 24, "key")


def test_request_failure_resume_and_exact_denominator(offline):
    ask = B.A.V.S.ask_json

    def interrupt(*args, **kw):
        if kw["log"].name == "model_8.log":
            raise RuntimeError("offline")
        return "invalid"

    ask.side_effect = interrupt
    with pytest.raises(RuntimeError, match="模型服务中断"):
        B.run()
    assert 9 <= ask.call_count < 936
    ask.side_effect = None
    B.run()
    assert ask.call_count == 937  # 936 个回答，另有一次服务中断没有返回回答
    sims = B.A.simulate
    assert sims.call_count == 39 and {x.args[0] for x in sims.call_args_list} == set(B.data.split()["test"])
    summary = (B.ROOT / "summary.md").read_text()
    assert "全部 39 件 | 936" in summary and "936（100.00%）" in summary
    assert "28 件 | 672" in summary and "11 件 | 264" in summary
    B.run()
    assert sims.call_count == 39 and ask.call_count == 937
    folder = B.ROOT / B.data.split()["test"][0]
    saved = B.K.read(folder / "results.json")
    saved["scores"][0]["held"] = True
    B.save(folder / "results.json", saved)
    with pytest.raises(ValueError, match="复核"):
        B.report()


def test_wrong_protocol_cannot_pass_offline_check(offline):
    B.save(B.ROOT / "protocol.json", {"seed": 7001})
    with pytest.raises(ValueError, match="已有记录"):
        B.run(check_only=True)
    B.A.V.S.ask_json.assert_not_called()
    B.A.simulate.assert_not_called()


def test_resume_pre_lift_recording_stamp(offline):
    _, old = B.prepare()
    old["files"].pop("lift_trace.py")
    old["files"]["action_b.py"] = "4bafdcfe3006002a923c267f73f9ba6e9339e55844dc0cf5ccb53a5e2872f6ee"
    path = B.ROOT / "protocol.json"
    B.save(path, old)
    B.run(check_only=True)
    assert B.K.read(path) == old
    assert not (B.ROOT / "lift_protocol.json").exists()
    B.A.V.S.ask_json.assert_not_called()
    B.A.simulate.assert_not_called()
