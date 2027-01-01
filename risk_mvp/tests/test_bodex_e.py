"""只读分组与接口替身。无需模型、实际抓姿生成、GPU 或仿真。"""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import json
import numpy as np
import pytest
import trimesh

from risk_mvp.frontend import bodex_e as B, bodex_e_eval as E, bodex_e_planner as planner


def test_scope(tmp_path, monkeypatch):
    ids = B.targets()
    assert len(ids) == 39 and len(ids) * B.N == 936 and B.SEED == 8002
    assert not set(ids).intersection(B.data.split()["train"])
    assert B.P.COUNT == 100 and B.P.HAND == 4 and E.LIFT_M == 0.05
    assert E.LIFT_TICKS == E.HOLD_TICKS == 120
    assert all(o not in ids for o in B.prior.OBJECTS)
    with pytest.raises(ValueError):
        B.layout_inputs("ph_apple", {})
    monkeypatch.setattr(B, "ROOT", tmp_path)
    fixtures = B.fixtures(ids)
    assert set(fixtures) == {"h_big_cookie", "h_egg"}
    assert fixtures["h_big_cookie"]["cuboid"]["stand"]["dims"] == [0.05] * 3
    assert (tmp_path / "egg_support.obj").stat().st_size > 0


def test_frozen_generation_and_mount(tmp_path, monkeypatch):
    single = tmp_path / "test_object"
    (single / "mesh").mkdir(parents=True)
    trimesh.creation.box([0.1] * 3).export(single / "mesh/simplified.obj")
    (tmp_path / "mount.json").write_text(
        json.dumps(dict(height=0.2, parts=dict(test=trimesh.creation.box().vertices.tolist())))
    )
    gen = Mock(return_value="upstream")
    monkeypatch.setattr(planner.D.C, "generator", gen)

    def init(self, folder):
        self.synth = planner.D.C.generator(folder.parent)
        self.folder = folder
        self.meta = {"fixtures": {folder.name: {"cuboid": {"stand": {"height": 0.05}}}}}

    def select(self, layout, object_pose, ee, q):
        self.environment = {"cuboid": {"table": {}}}
        self.keys = None
        return dict(keys=None, stats=dict(valid=0))

    monkeypatch.setattr(planner.Base, "__init__", init)
    monkeypatch.setattr(planner.Base, "select", select)
    # 子进程按相同方式挂接 C 的消息循环。
    monkeypatch.setattr(planner.D.C, "Planner", planner.Planner)
    plan = planner.Planner(single)
    assert plan.synth == "upstream"
    gen.assert_called_once_with(tmp_path)
    assert plan.select(23, [0, 0, 0, 1, 0, 0, 0], None, None)["keys"] is None
    assert set(plan.environment["cuboid"]) == {"stand", "table"}
    for name in ("motion", "inverse", "robot"):
        assert getattr(type(plan), name) is getattr(planner.D.Planner, name)


def test_profile_uses_d_path_and_fixed_squeeze():
    path = np.array([[1.0] * 6 + [0.9] * 12, [0.4] * 6 + [0.9] * 12])
    q = E.lift_commands(np.zeros(18), path)
    assert q.shape == (120, 18)
    np.testing.assert_allclose(q[29:60, :6], 0.2)
    np.testing.assert_allclose(q[-1], path[-1])
    np.testing.assert_allclose(q[:, 6:], 0.9)
    assert q[:, 0].max() > 0.96


def row(status="complete"):
    ticks = [3, 3, 3, 120, 120] if status == "complete" else [3, 0, 0, 0, 0]
    return dict(layout=7, status=status, steps=sum(ticks), stage_ticks=ticks, n_attempts=1)


def test_shared_scorer():
    f = np.zeros((249, 5))
    f[:, 4] = 0.4
    gap = np.full(121, 0.01)
    support = np.zeros(121, bool)
    lay = dict(layout=7, threshold_N=4)

    def check():
        actual = E.score(row(), lay, f, gap, support)
        expected = B.five.summarize(f[:, None, :], [4], gap[:, None], support[:, None], np.array([True]))[0]
        assert actual == dict(expected, layout=7)
        return actual

    assert check()["safe"]
    f[:2, 3] = 5
    assert check()["safe"]
    f[2, 3] = 5
    assert check()["damaged"] and check()["held"] and not check()["safe"]
    f[:3, 3] = 0
    support[0] = True
    assert not check()["held"] and not check()["lost_hold"]
    support[0] = False
    f[-1, 4] = 0
    assert not check()["safe"] and check()["lost_hold"]
    with pytest.raises(ValueError):
        E.score(row(), lay, f, gap[1:], support[1:])


def test_partial_damage():
    r = E.score(row("motion"), dict(layout=7, threshold_N=4), np.full((3, 5), 5), np.empty(0), np.empty(0))
    assert not r["valid"] and r["damaged"] and not r["safe"]


@pytest.mark.parametrize("status", ["no_plan", "motion", "complete", "moved", "redundant"])
def test_first_grasp_and_sampling(tmp_path, monkeypatch, status):
    yaw = 123.0
    calls = []
    center = np.array([-0.51, -0.11, 0.25])

    def step(q, ticks=1):
        sc.target = q.copy()

    def object_pose():
        return (
            np.array([center + [0.015 if status == "moved" and calls else 0.0, 0.0, 0.0]]),
            E.yaw_mat(yaw)[None],
        )

    def wrist_pose():
        return np.array([[0.0, 0.0, 0.25 if status == "redundant" and calls else 0.0]]), np.array(
            [[1.0, 0.0, 0.0, 0.0]]
        )

    sc = NS(
        center0=np.array([-0.5, -0.11, 0.25]),
        reset=Mock(),
        set_mass=Mock(),
        mass_kg=0.1,
        set_friction=Mock(),
        set_gains=Mock(),
        step=step,
        target=np.zeros((1, 18)),
        q=lambda: np.zeros((1, 18)),
        object_pose=object_pose,
        wrist_pose=wrist_pose,
    )

    def request(**msg):
        if "layout" in msg:
            assert set(msg) == {"layout", "ee", "q", "object_pose"} and msg["layout"] == 7
            return dict(keys=None if status == "no_plan" else [], stats=dict(valid=95))
        calls.append(msg["stage"])
        if status == "motion" and msg["stage"] == 1:
            return dict(failure="IK_FAIL")
        return dict(targets=np.ones((2, 18)).tolist())

    class Recorder:
        def __init__(self, *a):
            self.forces = []
            self.gap = []
            self.support = []

        def sample(self, check):
            self.forces.append(np.full((1, 5), 1.0))
            if check:
                self.gap.append(np.array([len(self.forces) / 1000]))
                self.support.append(np.array([False]))

    monkeypatch.setattr(E.five, "Recorder", Recorder)
    lay = dict(layout=7, shift_xy=[-0.01, 0], yaw_deg=yaw, mu=0.63, mass_factor=0.8, threshold_N=4.0)
    r, raw = E.execute(sc, tmp_path, lay, request, dict(base_to_wrist=np.eye(4)))
    np.testing.assert_allclose(sc.reset.call_args.kwargs["yaw"], [np.deg2rad(yaw)])
    np.testing.assert_allclose(sc.set_mass.call_args.args[0], [0.08])
    assert r["status"] == status and r["n_attempts"] <= 1
    assert calls == sorted(set(calls))
    if status == "complete":
        assert r["stage_ticks"] == [6, 6, 6, 120, 120]
        assert raw["forces"].shape == (258, 5)
        np.testing.assert_allclose(raw["gap"], np.arange(138, 259) / 1000)
        assert r["score"]["safe"]
        timeline = E.lift_trace.timeline(tmp_path / "7", 7, **raw)
        np.testing.assert_allclose(timeline["gap"], np.arange(19, 259) / 1000)
    else:
        assert not r["score"]["valid"] and not r["score"]["safe"]
    B.save(tmp_path / "result.json", r)


def test_resume_and_corrupt_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "ROOT", tmp_path)
    oid = B.targets()[0]
    folder = tmp_path / oid / "7"
    lay = dict(layout=7, threshold_N=4)
    entry = dict(key="object-batch")
    assert B.verify(oid, lay, entry) is None
    folder.mkdir(parents=True)
    B.save(folder / "selection.json", {})
    np.savez_compressed(folder / "candidates.npz", poses=np.empty(0))
    raw = dict(forces=np.ones((249, 5)), support=np.zeros(121, bool), gap=np.ones(121))
    r = dict(
        row(),
        object=oid,
        seed=B.SEED,
        key=entry["key"],
        score=E.score(row(), lay, **raw),
        candidates=B.K.digest(folder / "candidates.npz"),
        selection=B.K.digest(folder / "selection.json"),
    )
    B.save(folder / "result.json", r)
    np.savez_compressed(folder / "five.npz", **raw)
    assert B.verify(oid, lay, entry)["score"]["safe"]
    raw["forces"][0:3, 4] = 10
    np.savez_compressed(folder / "five.npz", **raw)
    with pytest.raises(ValueError, match="重算"):
        B.verify(oid, lay, entry)


def test_cpu_guard(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit, match="5090"):
        B.run(None)


def test_all_936_paired_and_interrupted_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "ROOT", tmp_path)
    monkeypatch.setattr(B.five, "ROOT", tmp_path / "reference")
    monkeypatch.setattr(B.reference, "load", Mock(return_value=None))
    ids = B.targets()
    stamp = dict(seed=8002, n=24, objects=ids, inputs={})
    results = {}

    def fake_score(i):
        return dict(
            layout=i,
            safe=i < 10,
            held=i < 12,
            damaged=i >= 10,
            lost_hold=False,
            valid=True,
            peak_N=3.0,
            sustained_N=2.0,
        )

    for oid in ids:
        layouts = [dict(layout=i) for i in range(24)]
        batch = dict(rows=[fake_score(i) for i in range(24)])
        B.save(B.five.ROOT / "ours" / oid / "score.json", batch)
        B.save(tmp_path / oid / "layouts.json", layouts)
        stamp["inputs"][oid] = dict(reference=B.W.digest(batch), layouts=B.W.digest(layouts))
        for i in range(24):
            results[oid, i] = dict(status="complete", score=fake_score(i))
    B.save(tmp_path / "protocol.json", stamp)
    last = results.pop((ids[-1], 23))
    monkeypatch.setattr(B, "verify", lambda o, l, e: results.get((o, l["layout"])))
    with pytest.raises(ValueError, match="未完成"):
        B.report()
    assert not (tmp_path / "summary.md").exists()

    def finish(o):
        assert o == ids[-1]
        results[o, 23] = last
        return True

    launch = Mock(side_effect=finish)
    monkeypatch.setattr(B, "launch", launch)
    monkeypatch.setattr(B.D.P, "require_5090", lambda: "mock")
    monkeypatch.setattr(B, "prepare", lambda: stamp)
    monkeypatch.setattr(B.torch.cuda, "mem_get_info", lambda device: (28 * 2**30, 32 * 2**30))
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    B.run(None)
    B.run(None)
    launch.assert_called_once_with(ids[-1])
    text = (tmp_path / "summary.md").read_text()
    assert "390/936" in text and "280/672" in text and "110/264" in text
    assert "完整执行 936" in text
