"""仅用合成网格和替身核对 F 的几何、观测、队列和冻结，不启动训练、仿真或模型。"""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import trimesh

from risk_mvp import scene
from risk_mvp.frontend import hundred_f as X, hundred_f_jobs as F
from risk_mvp.frontend import surface_check as C, surface_cloud as S, kin, grasp_need
from risk_mvp.frontend.hundred_e_jobs import H, J

W, K = X.W, X.K
STAND = dict(stand=dict(lift=0.05, box=True, posts=[(0.0, 0.0, 0.05, 0.025)]))


def observe_mesh(mesh, center, info=None):
    lays = [dict(layout=0, yaw_deg=0.0)]
    return S.observations("test", lays, 61001, S.sample_surface(mesh), S.environment(info or {}), [center])[
        0
    ]


def test_open_cavity_and_lid():
    # 四面壁和一个底面围成的开口容器。比较同形状带盖的几何，验证开口没有被填平。
    walls = []
    for xyz, center in [
        ((0.11, 0.11, 0.005), (0, 0, -0.04)),
        ((0.006, 0.11, 0.08), (-0.052, 0, 0)),
        ((0.006, 0.11, 0.08), (0.052, 0, 0)),
        ((0.11, 0.006, 0.08), (0, 0.052, 0)),
        ((0.11, 0.006, 0.08), (0, -0.052, 0)),
    ]:
        walls.append(trimesh.creation.box(xyz).apply_translation(center))
    mesh = trimesh.util.concatenate(walls)
    origin = np.array([-0.5, -0.13, 0.245])
    obs = observe_mesh(mesh, origin)
    old = kin.check
    with C.installed():
        obj = kin.ObjectHull(obs)
        assert kin.check == C.check and obj is C.surface(obs)
        assert grasp_need.centroid is C.centroid
        center, wall, floor = obj.sdf(
            origin + np.array([[0.0, 0.0, 0.0], [0.052, 0.0, 0.0], [0.0, 0.0, -0.04]])
        )
        assert center > 0.02 and wall < 0.002 and floor < 0.002
        inner = origin + [0.049, 0, 0]
        assert obj.normal(inner, origin)[0] < -0.8
        closed = observe_mesh(trimesh.creation.box((0.11, 0.11, 0.08)), origin)
        assert kin.ObjectHull(closed).sdf(origin[None, :])[0] < 0
    assert kin.check is old and grasp_need.centroid is not C.centroid


def test_support_boundaries_and_gap():
    env = C.Environment(S.environment(STAND))
    p = np.array([*scene.OBJECT_XY, scene.TABLE_TOP_Z])
    d = env.gap(p + [[0, 0, 0.040], [0.034, 0, 0.04], [0, 0, 0.060], [0.034, 0, -0.003]])
    np.testing.assert_allclose(d, [-0.01, 0.009, 0.01, -0.003], atol=1e-6)
    assert env.gap(np.array([[0.8, 0, 0.19]]))[0] > 0


def test_descend_and_close_separate_support(monkeypatch):
    origin = np.array([*scene.OBJECT_XY, 0.255])
    obs = observe_mesh(trimesh.creation.box((0.072, 0.033, 0.006)), origin, STAND)
    monkeypatch.setattr(kin, "close_ticks", lambda *args: 2)
    plan = dict(finger_set="pinch", quat=[1.0, 0, 0, 0], offset=origin - obs["center"])

    class Dummy:
        def __init__(self, dx, move=False):
            self.dx = dx
            self.move = move

        def body_points(self, q):
            moving = self.move and q[1] > 0.1
            return {"dummy": np.array([[0.0 if moving else self.dx, 0.0, -0.012]])}

    hit = C.check(obs, plan, Dummy(0.0))
    free = C.check(obs, plan, Dummy(0.034))
    assert hit["predicted"] == "table" and hit["table_while_closing"]
    assert free["predicted"] == "never_touched" and not free["table_while_closing"]
    with patch.object(kin, "hand_fields", return_value=(np.zeros(12), np.ones(12), ("thumb", "index"))):
        moving = Dummy(0.034, True)
        monkeypatch.setattr(kin, "close_ticks", lambda *args: 22)
        case = C.check(obs, plan, moving)
        assert case["gap_table_m"] > 0 and case["gap_closing_m"] < 0 and case["table_while_closing"]


def test_contact_normals_support_and_self_collision():
    sc = NS(
        obj_link=9,
        robot_links=(2, 7),
        table_links=(1, 2),
        stand=[NS(link_start=7, link_end=8)],
        finger_link={"thumb": NS(idx=3), "index": NS(idx=4)},
    )
    # 内外壁受力相反；同一关节的自接触和无效填充值均不算支座或物体接触。
    raw = dict(
        link_a=[[3, 9, 3, 7, 3, 5, 7]],
        link_b=[[9, 4, 1, 3, 4, 9, 3]],
        valid_mask=[[1, 1, 1, 1, 1, 1, 0]],
        force_a=np.array(
            [[[-2, 0, 0], [-3, 1, 0], [0, 0, 4], [0, 0, 5], [0, 0, 9], [1, 0, 0], [0, 0, 9]]], float
        ),
        normal=np.tile([-1.0, 0.0, 0.0], (1, 7, 1)),
        position=np.zeros((1, 7, 3)),
    )
    res = F.contact_summary(sc, raw)
    assert res["thumb"]["fn"][0] == 2 and res["index"]["fn"][0] == 3
    assert res["thumb"]["normal"][0, 0] == 1 and res["index"]["normal"][0, 0] == -1
    assert res["index"]["tangential"][0] == 1
    assert res["table_robot_N"][0] == 9 and res["other_robot_obj_N"][0] == 1


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for namespace in [X, F]:
        monkeypatch.setattr(namespace, "ROOT", tmp_path / "hundred_F")
    X.ROOT.mkdir()
    monkeypatch.setattr(X, "PARENT", tmp_path / "hundred_E")
    monkeypatch.setattr(X, "EDITOR", X.ROOT / "editor")
    X.PARENT.mkdir()
    src = X.PARENT / "frozen.py"
    src.write_text("def candidates(obs): pass\ndef plan(obs): pass\n")
    monkeypatch.setattr(X, "PARENT_SHA", K.digest(src))
    J.save(X.PARENT / "pose.json", dict(sha256=X.PARENT_SHA, train=W.train(), round=5))
    J.save(X.PARENT / "rounds/v5/feedback.json", dict(sha=X.PARENT_SHA, objects={k: {} for k in W.train()}))
    J.save(X.ROOT / "protocol.json", {})
    return X.ROOT


def test_cpu_gpu_replay_exact_and_resume(folder, monkeypatch):
    oid = W.train()[0]
    mesh = trimesh.creation.box((0.04, 0.04, 0.05))
    origin = np.array([*scene.OBJECT_XY, 0.226])
    info = dict(mesh=mesh, extent_m=list(mesh.extents))
    calls = []
    measured = []
    monkeypatch.setattr(W, "inputs", lambda o: ({o: dict(mu=0.5)}, None))
    monkeypatch.setattr(F, "geometry", lambda *args: (info, origin))
    monkeypatch.setattr(W.D.P, "require_5090", lambda: None)
    monkeypatch.setattr(W.G, "scene_assets", lambda *args: nullcontext())
    monkeypatch.setattr(H, "threshold_range", lambda o: (4, 15))
    monkeypatch.setattr(J.T, "check_scene", lambda *args: None)
    reader = K.read
    monkeypatch.setattr(K, "read", lambda p: {} if p.name == "tactile_layout.json" else reader(p))

    def candidates(obs):
        assert kin.check is C.check
        assert obs["points"].shape == (8192, 3) and obs["env_points"].shape == (32768, 3)
        measured.append(obs["center"].copy())
        return [
            (dict(finger_set="pinch", offset=[0.01, 0.01, 0.15 + n * 0.002], quat=[1.0, 0, 0, 0]), n)
            for n in range(4)
        ]

    def load_policy(path):
        assert kin.check is C.check
        return NS(candidates=candidates)

    monkeypatch.setattr(H, "load_policy", load_policy)

    def runner(o, lays, **opts):
        assert opts == dict(backend="gpu", hold="sufficient", hold_k=8, damage=False)
        state = NS(
            sc=NS(info=info, center0=origin, finger_contacts=Mock(), scene=Mock()),
            hull=np.eye(3),
            lays=lays,
            centers=W.centers(origin, lays),
        )

        def run(plans):
            assert H.MAX_ATTEMPTS == 1 and len(plans) == 24
            for i, p in plans.items():
                np.testing.assert_array_equal(p["center_meas"], measured[len(calls) * 24 + i])
            calls.append(o)
            return {
                i: dict(
                    lift_m=0.05,
                    hold_contact_frac=dict(thumb=1, index=1),
                    pre_touch=False,
                    first_loss=(None, None),
                    forces_used=p["forces"],
                )
                for i, p in plans.items()
            }

        state.run = run
        return state

    construct = Mock(side_effect=runner)
    monkeypatch.setattr(H, "SimRunner", construct)
    batch = folder / "v1"
    before = H.api.observe
    F.plan_batch(batch, oid)
    assert len(measured) == 48
    F.simulate_batch(batch, oid, X.DEV)
    assert len(calls) == 2 and construct.call_count == 1 and H.api.observe is before
    assert W.ROOT != F.ROOT
    with patch.object(W, "ROOT", folder):
        assert W.missing(batch, oid) == []
        F.plan_batch(folder / "v2", oid)
        assert W.missing(folder / "v2", oid) == []
        assert W.results(folder / "v2", oid, X.DEV[0])[2] == "v1"


def test_require_parent_snapshot_and_no_holdout(folder):
    assert X.parent() == X.PARENT / "frozen.py"
    assert not set(W.G.split()["test"]) & set(W.train())
    with pytest.raises(ValueError, match="留出"):
        F.plan_batch(folder, "h_big_cookie")
    X.parent().write_text("changed")
    with pytest.raises(ValueError, match="起点"):
        X.parent()


def test_training_only_complete_rounds(folder, monkeypatch):
    edited = []

    def edit(args, stdout, **kw):
        assert args == ["bash", str(X.LAUNCH), "edit"]
        stdout.write(
            "codex_agent.sh: model gpt-6.3-astra, reasoning effort ultra\nmodel: gpt-6.3-astra\nreasoning effort: ultra\n"
        )
        history = K.read(X.EDITOR / "history.json")
        assert history["train"] == W.train()
        assert len(K.read(X.EDITOR / "best.json")) == 60
        i = history["next_round"]
        if i == 1:
            assert K.digest(X.EDITOR / "policy.py") == X.PARENT_SHA
        elif i == 3:
            (X.EDITOR / "STOP").write_text("done")
            return
        else:
            assert len(K.read(X.EDITOR / "last.json")) == 60
        edited.append(i)
        with (X.EDITOR / "policy.py").open("a") as f:
            f.write(f"\nSHIFT={i}\n")
        (X.EDITOR / "notes.txt").write_text("调整")

    def results(directory, oid, seed):
        won = 12 if directory.name == "v1" else 15
        rows = []
        for i in range(24):
            a = dict(plan=dict(finger_set="pinch", offset=[0, 0, 0.11]))
            rows.append(dict(first="held" if i < won else "never_touched", attempts=[a]))
        return rows, [dict(needs=[1.0, 2.0, 3.0, 4.0])] * 24, directory.name

    monkeypatch.setattr(X.subprocess, "run", edit)
    monkeypatch.setattr(F, "evaluate", Mock())
    monkeypatch.setattr(W, "results", results)
    X.optimize(3, 2)
    X.optimize(3, 2)
    assert edited == [1, 2] and F.evaluate.call_count == 2
    pose = K.read(folder / "pose.json")
    assert pose["start"] == X.PARENT_SHA and pose["sha256"] == K.digest(folder / "frozen.py")
    assert pose["round"] == 2 and pose["dev_held"] == [900, 900]
    assert "1800/2880" in (folder / "summary.md").read_text()
