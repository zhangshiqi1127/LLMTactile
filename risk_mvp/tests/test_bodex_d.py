"""只核对几何、缓存与执行协议。使用已有记录和替身，不启动求解或仿真。"""
from collections import Counter
import copy
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial import ConvexHull
import trimesh

from risk_mvp.frontend import bodex_d as D, bodex_d_mount as M, bodex_d_planner as worker

C = D.C


def box(size, center):
    return np.asarray(trimesh.creation.box(extents=size).vertices) + center


def test_separate_parts_and_origin(tmp_path):
    nodes = []
    for i in range(3):
        trimesh.creation.box([0.02, 0.02, 0.02]).export(tmp_path / f"{i}.obj")
        nodes.append(
            f'<collision><origin xyz="{i*.04} 0 0"/><geometry><mesh filename="{i}.obj"/></geometry></collision>'
        )
    robot = tmp_path / "arm.urdf"
    robot.write_text(
        f"""<robot name="fixture">
    <joint name="p" type="fixed"><parent link="Flange_base_link"/><child link="right_hand_link"/><origin xyz="0 0 .01"/></joint>
    <joint name="c" type="fixed"><parent link="Flange_base_link"/><child link="camera_link"/><origin xyz="0 .08 0" rpy="1.5707963267948966 0 0"/></joint>
    <link name="camera_link"><collision><origin xyz="0 0 .013"/><geometry><box size=".042 .042 .026"/></geometry></collision></link>
    <link name="Flange_base_link">{''.join(nodes)}</link></robot>"""
    )
    base = np.eye(4)
    base[:3, 3] = [0.1, 0, 0.01]
    parts = M.assembly(robot, base)
    assert set(parts) == {"D405", "flange_0", "flange_1", "flange_2"}
    np.testing.assert_allclose(np.mean(parts["D405"], axis=0), [0.1, 0.067, 0], atol=1e-8)
    np.testing.assert_allclose(np.ptp(parts["D405"], axis=0), [0.042, 0.026, 0.042], atol=1e-8)
    m = M.Mount(parts, -0.1)
    m.set_object(box([0.008] * 3, [0.12, 0, 0]), [0, 0, 0, 1, 0, 0, 0])
    assert m.blocked(np.eye(4)) is None
    m.set_object(box([0.008] * 3, [0.141, 0, 0]), [0, 0, 0, 1, 0, 0, 0])
    assert m.blocked(np.eye(4)) == "flange_1_object"
    assert m.blocked(np.eye(4), check_object=False) is None


def test_mount_table_actual_apple_targets():
    # 用装配文件中的真实 D405 固定关节和碰撞盒，核对 C 两个抓取目标的离线高度。
    root = M.ET.parse("ur7e_xhand_sim/sources/ur5_xhand.urdf")
    base = np.array(D.K.read(D.SOURCE / "protocol.json")["base_to_wrist"])
    camera = root.find("link[@name='camera_link']/collision")
    mat = base @ np.linalg.inv(M.P.origin(root.find("joint[@name='Flange2hand_fixed_joint']")))
    mat = mat @ M.P.origin(root.find("joint[@name='camera_joint']")) @ M.P.origin(camera)
    verts = box(np.fromstring(camera.find("geometry/box").get("size"), sep=" "), [0, 0, 0])
    mount = M.Mount({"D405": verts @ mat[:3, :3].T + mat[:3, 3]}, 0.2)
    for i, expected in enumerate([-0.03848, -0.01880]):
        keys = D.K.read(D.SOURCE / "ph_apple" / str(i) / "selection.json")["keys"]
        assert mount.blocked(M.P.matrix(keys[0])) is None
        assert mount.gap(M.P.matrix(keys[1]))["D405"] == pytest.approx(expected, abs=1e-5)
        assert mount.blocked(M.P.matrix(keys[1])) == "D405_table"


def test_spheres_and_existing_rules():
    v = box([0.042, 0.042, 0.026], [0, 0, 0])
    balls = M.inscribed({"D405": v})
    assert balls
    planes = ConvexHull(v).equations
    for b in balls:
        assert b["radius"] > 0
        assert (planes[:, :3] @ b["center"] + planes[:, 3]).max() + b["radius"] <= 1e-10
    cfg = dict(
        ee_link="base",
        collision_link_names=["palm"],
        collision_spheres=dict(palm=[dict(radius=0.01)]),
        self_collision_ignore=dict(palm=["index"]),
        self_collision_buffer=dict(palm=0.001),
    )
    robot = M.attach(dict(kinematics=copy.deepcopy(cfg)), balls)
    attached = robot["kinematics"]
    assert attached["collision_spheres"]["base"] == balls
    assert attached["collision_link_names"] == ["palm", "base"]
    for k in ("collision_spheres", "self_collision_ignore", "self_collision_buffer"):
        assert attached[k]["palm"] == cfg[k]["palm"]


def test_geometry_mask_preserves_original_ik_alignment(monkeypatch):
    instance = object.__new__(worker.Planner)
    instance.mount = M.Mount({"D405": box([0.01] * 3, [0, 0, 0])}, 0.0)
    instance.excluded = Counter()
    poses = np.array([[0, 0, h, 1, 0, 0, 0] for h in (0.01, 0.1, 0.002, 0.3)])
    original = np.arange(18).reshape(3, 6)
    monkeypatch.setattr(
        worker.C.Planner, "inverse", lambda self, p: (np.array([True, False, True, True]), original)
    )
    mask, arms = instance.inverse(poses)
    assert mask.tolist() == [True, False, False, True]
    np.testing.assert_array_equal(arms, original[[0, 2]])
    assert instance.excluded == {"D405_table": 1}


def test_no_synthesis_on_cache_failure(tmp_path, monkeypatch):
    instance = object.__new__(worker.Planner)
    instance.folder = tmp_path / "ph_apple"
    instance.protocol = {"caches": {"ph_apple": {"0": "old"}}}
    parent = Mock(side_effect=AssertionError)
    monkeypatch.setattr(worker.C.Planner, "select", parent)
    with pytest.raises(FileNotFoundError):
        instance.select(0, None, None, None)
    (instance.folder / "0").mkdir(parents=True)
    (instance.folder / "0/candidates.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="禁止"):
        instance.select(0, None, None, None)
    parent.assert_not_called()


def test_path_does_not_skip_mount_after_pregrasp(monkeypatch):
    import torch

    instance = object.__new__(worker.Planner)
    instance.mount = M.Mount({"D405": box([0.01] * 3, [0, 0, 0])}, 0.0)
    reply = dict(targets=np.zeros((3, 18)).tolist())
    monkeypatch.setattr(worker.C.Planner, "motion", lambda *args: reply)
    state = SimpleNamespace(
        ee_position=torch.tensor([[0, 0, 0.1], [0, 0, 0.002], [0, 0, 0.08]]),
        ee_quaternion=torch.tensor([[1.0, 0, 0, 0]] * 3),
    )
    instance.ik = SimpleNamespace(kinematics=SimpleNamespace(get_state=lambda q: state))
    monkeypatch.setattr(torch, "as_tensor", lambda *a, **k: None)
    for stage in (0, 1, 2, 3):
        assert instance.motion(stage, None, None) == dict(failure="D405_table frame 1")


def test_immutable_reuse_and_pairing(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "ROOT", tmp_path)
    assert D.K.digest(D.SOURCE / "protocol.json") == D.PROTOCOL_SHA
    cache = D.copy_candidates()
    D.K.save(tmp_path / "mount.json", dict(caches=cache))
    count = 0
    for oid, i in D.batches():
        src = D.SOURCE / oid / i
        dst = tmp_path / oid / i
        shutil.copyfile(src / "result.json", dst / "result.json")
        selection = D.K.read(src / "selection.json")
        count += selection["stats"]["valid"]
        selection["mount_gap_m"] = [{"fixture": 0.0}] * 3
        D.K.save(dst / "selection.json", selection)
    assert count == 891
    D.report()
    assert len(list(D.paired())) == 9
    assert "+38.74 → +38.74" in (tmp_path / "summary.md").read_text()
    monkeypatch.setattr(D.subprocess, "call", Mock(side_effect=AssertionError))
    assert all(D.launch(o) for o in D.OBJECTS)
    (tmp_path / "ph_apple/0/candidates.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="候选改变"):
        D.report()
