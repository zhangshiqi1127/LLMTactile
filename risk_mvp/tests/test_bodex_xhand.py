"""只做接口检查。无 GPU、无外部求解器时也能验证坐标、首抓计数和缓存。"""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from risk_mvp.frontend import bodex_xhand as X, bodex_backend as B


def pair():
    q = np.zeros((2, 19))
    q[:, 3] = 1.0
    q[0, 7] = 0.1
    q[1, 7] = 0.3
    q[1, 8] = 1.5
    return q


@pytest.mark.parametrize("mode", ["pinch", "tripod"])
def test_real_config(tmp_path, mode):
    src = Path(os.environ.get("BODEX_SRC", "outputs/bodex/BODex_api"))
    if not src.is_dir():
        pytest.skip("未安装 BODex_api")
    cfg, t, basis = B.configure(src / "src/bodex/content", X.URDF, X.HAND_JOINTS, mode, tmp_path)
    assert len(cfg["grasp_contact_strategy"]["contact_points_name"]) == len(
        X.L.FINGER_SETS[mode]["fingers"]
    )
    robot = yaml.safe_load(Path(cfg["robot_file"]).read_text())["robot_cfg"]["kinematics"]
    model = ET.parse(robot["urdf_path"])
    for mesh in model.findall(".//mesh"):
        assert (Path(robot["asset_root_path"]) / mesh.get("filename")).is_file()
    limits = [model.find(f"joint[@name='{name}']/limit") for name in X.HAND_JOINTS]
    for attr, expected in (("lower", X.api.HAND_LOWER), ("upper", X.api.HAND_UPPER)):
        np.testing.assert_allclose([float(l.get(attr)) for l in limits], expected)
    np.testing.assert_allclose(t, [-0.1, -0.03, -0.01])
    np.testing.assert_allclose(basis, Rotation.from_euler("y", 90, degrees=True).as_matrix(), atol=1e-5)


def test_right_wrist_wxyz():
    raw = pair()[None, None, :, :]
    raw[0, 0, :, 0] = 0.01
    raw[0, 0, :, 3:7] = np.sqrt(0.5) * np.array([1, 0, 0, 1])
    basis = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    w = B.wrist_poses(raw, [-0.1, -0.03, -0.01], basis)
    np.testing.assert_allclose(w[0, 0, 1, :3], [0.04, -0.1, -0.01])
    np.testing.assert_allclose(w[0, 0, 1, 3:7], [0.5, -0.5, 0.5, 0.5])
    np.testing.assert_array_equal(raw[..., 7:], w[..., 7:])


def test_cloud_no_rescale(tmp_path):
    cloud = B.trimesh.creation.box(extents=[0.05, 0.06, 0.08]).vertices + [0.01, 0.02, 0.03]
    w, name, c, l = B.make_world(cloud, tmp_path, 1)
    assert w["cuboid"]["table"]["pose"][2] == pytest.approx(-0.11)
    np.testing.assert_allclose(c, [0.01, 0.02, 0.03])
    assert l == pytest.approx(np.linalg.norm([0.05, 0.06, 0.08]) / 2)
    obj = w["mesh"][name]
    assert obj["scale"] == 1.0
    v = ET.parse(obj["urdf_path"]).find("link/visual/geometry/mesh")
    assert v.get("scale") == "1 1 1" and tmp_path / v.get("filename") == Path(obj["file_path"])


def test_select_and_no_plan():
    q = pair()
    r = next(X.ranked_plans([q * np.nan, q, q], [True, False, True], [[0], [0], [0.01]], [[0], [0], [0.003]], "tripod"))
    assert r["index"] == 2 and r["converged"]
    assert r["squeeze"][:2] == pytest.approx([0.5, 1.57])
    q[1, 8] = 1.7
    assert not list(X.ranked_plans([q], [True], [[0]], [[0]], "pinch"))
    assert X.execute(None, [], [None], "pinch") == {}
    result = X.records("example", [dict(layout=0, yaw_deg=5, mu=0.4, mass_factor=1)], [None], {})
    assert len(result) == 1 and not result[0]["held"] and result[0]["first"] == "no_plan"


def test_cache_without_ground_truth(tmp_path, monkeypatch):
    calls = []

    def fake(cmd, check, env):
        calls.append(cmd)
        with np.load(cmd[-2], allow_pickle=False) as z:
            assert set(z.files) == {"points", "settings"}
            assert set(json.loads(z["settings"].item())) == {"joints", "mode", "urdf", "seed"}
        np.savez(
            cmd[-1],
            revision=B.REV,
            poses=pair()[None, None],
            success=[[True]],
            grasp_error=[[[0.0]]],
            dist_error=[[[0.0]]],
        )

    monkeypatch.setattr(X.subprocess, "run", fake)
    obs = [dict(points=np.eye(3), mass=999, mu=0.1)]
    monkeypatch.setattr(X.bodex_filter, "choose", lambda sc, obs, plans: ([next(plans[0])], [{}]))
    out = tmp_path / "screened"
    out.mkdir()
    old = tmp_path / "plans.json"
    old.write_text("old")
    with pytest.raises(FileNotFoundError):
        X.plan(obs, out, "pinch", 0, "worker", sc=None, cached_only=True)
    assert not calls
    for reuse in (False, True):
        assert X.plan(obs, out, "pinch", 0, "worker", sc=None, cached_only=reuse)[0]["converged"]
    assert len(calls) == 1
    assert old.read_text() == "old" and (out / "plans.json").is_file()
    obs[0]["points"] *= 2
    with pytest.raises(ValueError):
        X.plan(obs, out, "pinch", 0, "worker", sc=None, cached_only=True)


def test_contact_phase():
    h = np.ones((12, 2), bool)
    h[7, 1] = False
    assert X.first_loss(h, ["thumb", "index"], 4, 4) == ("index", "lost during lift")
    assert X.first_loss(h, ["thumb", "index"], 4, 3) == ("index", "lost during hold")


def test_orientation_and_position_command(monkeypatch):
    # 确认三个阶段直接使用关节位置目标，阈值只影响判损。
    class Dummy:
        mass_kg = 0.2

        def __init__(self):
            self.target = np.zeros((2, 18))
            self.history = []

        def reset(self, center, yaw):
            pass

        def set_mass(self, mass):
            pass

        def set_friction(self, mu):
            pass

        def set_gains(self, **kw):
            pass

        def step(self, q, ticks=1):
            self.target = q.copy()
            self.history.append(q.copy())

        def ik(self, p, quat):
            return np.c_[p, np.zeros_like(p)], np.zeros_like(p)

        def wrist_pose(self):
            return self.target[:, :3], np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))

        def object_pose(self):
            return self.wrist_pose()

        def finger_contacts(self):
            c = {f: dict(fn=np.ones(2), has=np.ones(2, bool)) for f in X.GE.ALL_FINGERS}
            if len(self.history) < 6:
                for f in c:
                    c[f]["has"][:] = False
            return dict(c, other_robot_obj_N=np.zeros(2), table_robot_N=np.zeros(2))

    monkeypatch.setattr(
        X.GE, "PHASE_TICKS", dict(settle=1, approach=1, descend=1, correct=11, close=4, hold=4)
    )
    monkeypatch.setattr(X.S, "LIFT_STAGES", (1, 1, 2))
    plan = next(X.ranked_plans([pair()], [True], [[0]], [[0]], "tripod"))
    sc = Dummy()
    runner = SimpleNamespace(
        sc=sc,
        centers=np.zeros((2, 3)),
        lays=[dict(yaw_deg=0, mu=0.5, mass_factor=1, threshold_N=t) for t in (0.9, 1.1)],
    )
    rows = X.execute(runner, [dict(center=np.zeros(3))] * 2, [plan, plan], "tripod")
    assert rows[0]["outcome"] == "broke" and rows[1]["outcome"] == "held"
    assert rows[1]["pre_wrist_mm"] == 0 and rows[1]["grasp_wrist_deg"] == 0
    assert rows[1]["close_contacts"] == ["thumb", "index", "middle"]
    np.testing.assert_allclose(sc.history[2][0, 6:], plan["pre"][7:], atol=1e-8)
    np.testing.assert_allclose(sc.history[6][0, 6:], plan["grasp"][7:])
    np.testing.assert_allclose(sc.history[-1][0, 6:], plan["squeeze"])


def test_new_holdout_uses_test_guard(monkeypatch):
    monkeypatch.setattr(X.D.P, "require_5090", lambda: None)
    monkeypatch.delenv("FRONTEND_HOLDOUT", raising=False)
    with pytest.raises(SystemExit, match="留出物体"):
        X.run(SimpleNamespace(object="ds_015_peach"))


def test_screening(monkeypatch):
    # 一个摆放先碰桌、提前触物、抬升不可达，另两个分别直接选中与无解。
    f = X.bodex_filter
    monkeypatch.setattr(f, "mount_points", lambda: np.zeros((0, 3)))
    monkeypatch.setattr(f.kin, "model", lambda: SimpleNamespace(body_points=lambda q: {"p": np.zeros((1, 3))}))
    obs = dict(center=np.array([-.5, -.1333, .26]), points=B.trimesh.creation.box(extents=[.04] * 3).vertices)

    def candidate(i, x, z=0.0):
        q = pair()
        q[:, [0, 2]] = [x, z]
        return dict(index=i, pre=q[0].tolist(), grasp=q[1].tolist())

    calls = []

    def ik(pos, quat):
        assert pos.shape == (3, 3) and quat.shape == (3, 4)
        calls.append(pos.copy())
        err = np.zeros((3, 6))
        if np.allclose(pos[0], [-.45, -.1333, .31]):
            err[0, 4] = .2
        return np.zeros_like(err), err

    def stop_on_first():
        yield candidate(4, -.07)
        pytest.fail("已找到可达候选，不继续检查")

    # 预抓手指已低于物体，但从上方下降时会穿过物体。
    bad = [candidate(0, .06, -.07), candidate(1, 0., -.04), candidate(2, .05)]
    choices = [iter(bad + [candidate(3, .06)]), stop_on_first(), iter(bad[:1])]
    selected, rejected = f.choose(SimpleNamespace(info={}, ik=ik), [obs] * 3, choices)
    assert [p and p["index"] for p in selected] == [3, 4, None]
    assert rejected == [dict(table=1, pre_touch=1, ik_lift=1), {}, dict(table=1)]
    assert len(calls) == 8
    np.testing.assert_allclose(calls[0][0], [-.45, -.1333, .38])


def test_fixed_support_and_grasp_contact(monkeypatch):
    f = X.bodex_filter
    monkeypatch.setattr(f, "mount_points", lambda: np.zeros((0, 3)))
    monkeypatch.setattr(f.kin, "model", lambda: SimpleNamespace(body_points=lambda q: {"p": np.zeros((1, 3))}))
    space = f.Workspace(SimpleNamespace(info={"stand": dict(box=True, posts=[(0., 0., .05, .025)])}))
    center = np.array([*f.scene.OBJECT_XY, f.scene.TABLE_TOP_Z + .07])
    obs = dict(center=center, points=B.trimesh.creation.box(extents=[.04] * 3).vertices)
    assert space.blocked(center[None] - [0., 0., .03]) == "support"
    assert space.blocked(center[None] + [.05, 0., -.03]) is None
    q = pair()
    q[0, 0] = .05
    q[1, 2] = -.03
    clear = q.copy()
    clear[1, 2] = .02
    ranked = X.ranked_plans([q, clear], [True, False], [[0], [.1]], [[0], [0]], "pinch")
    rejected = X.Counter()
    assert [p["index"] for p in f.clear_plans(obs, ranked, space, rejected)] == [1]
    assert rejected == dict(support=1)


def test_camera_can_hit_table_before_hand(tmp_path, monkeypatch):
    # 从真实装配文件单独取相机，保留它和手腕之间的全部固定变换。
    f = X.bodex_filter
    model = ET.parse("ur7e_xhand_sim/sources/ur5_xhand.urdf")
    for link in model.findall("link"):
        if link.get("name") != "camera_link":
            for collision in link.findall("collision"):
                link.remove(collision)
    path = tmp_path / "camera.urdf"
    model.write(path)
    camera = f.mount_points(path)
    assert camera.shape[0] >= 8
    monkeypatch.setattr(f, "mount_points", lambda: camera)
    monkeypatch.setattr(f.kin, "model", lambda: SimpleNamespace(body_points=lambda q: {"p": np.zeros((1, 3))}))
    wrist = np.array([*f.scene.OBJECT_XY, f.scene.TABLE_TOP_Z + .02])
    pose = pair()[0]
    # 让相机指向桌面。手腕在桌上方，只有相机进入桌面。
    direction = camera.mean(0)
    rot = Rotation.align_vectors([[0., 0., -1.]], [direction / np.linalg.norm(direction)])[0]
    pose[3:7] = np.roll(rot.as_quat(), 1)
    space = f.Workspace(SimpleNamespace(info={}))
    assert space.blocked(wrist[None]) is None
    assert space.blocked(f.hand_points(wrist, pose)) == "table"


def test_fixed_cube_cache_isolated():
    for oid in ("h_big_cookie", "h_small_cookie", "ph_crisps"):
        folder = X.result_folder(oid, "pinch", 8001, 24)
        assert folder.parent.name == "centered"
    assert X.result_folder("ph_apple", "tripod", 7001, 3).parent.name == "7001_3"
