"""离线核对坐标、筛选顺序、控制目标和口径。无求解器或物理仿真。"""
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from risk_mvp.frontend import bodex_c as C, bodex_c_protocol as P, bodex_c_planner as planner


def candidates():
    q = np.zeros((4, 3, 19))
    q[:, :, 3] = 1.0
    q[:, 1, 0] = [0.4, 0.3, 0.2, 0.1]
    q[:, 0, 7:] = 0.6
    q[:, 1, 7:] = 0.9
    q[:, 2, 7:] = 1.2
    return q


def test_protocol():
    assert set(C.OBJECTS) == {"ph_apple", "ph_coffee_box", "h_glue_stick"}
    assert C.A.SEED == 7001 and C.A.LAYOUTS == 3 and P.HAND == 4 and P.COUNT == 100
    assert all(len(h) == 64 for h in P.FILES.values())
    assert P.HOME[3] == pytest.approx(np.deg2rad(5))


def test_pre_and_frames():
    raw = candidates()
    raw[1, 1, 3:7] = [2**-0.5, 0, 0, 2**-0.5]
    q = P.pregrasp(raw)
    direction = np.array([1, -1, -4]) / np.sqrt(18.0)
    np.testing.assert_allclose(q[0, 0, :3], q[0, 1, :3] - 0.1 * direction)
    np.testing.assert_allclose(q[1, 0, :3], q[1, 1, :3] - 0.1 * np.array([1, 1, -4]) / np.sqrt(18.0))
    np.testing.assert_allclose(q[:, 0, 3:7], q[:, 1, 3:7])
    np.testing.assert_allclose(P.matrix(P.pose(P.matrix(q[1, 0]))), P.matrix(q[1, 0]), atol=1e-12)
    assert not np.shares_memory(q, raw)


def test_filter_before_ranking():
    raw = candidates()
    initial = np.array([0, 0, 0, 1, 0, 0, 0])

    def ik(p):
        m = np.array([True, True, True, False]) if len(p) == 4 else np.array([True, False])
        return m, np.zeros((m.sum(), 6))

    def clear(arms, q):
        assert q.shape == (3, 12) and arms.shape == (3, 6)
        np.testing.assert_allclose(q, 0.9)
        return np.array([True, False, True])

    keys, stats = planner.choose(raw, initial, ik, clear)
    assert stats == dict(valid=4, pre_ik=3, clear=2, grasp_ik=1, index=0)
    np.testing.assert_allclose(keys[0, 7:], 0.6 + 2 / 3 * (P.HOME - 0.6))
    np.testing.assert_allclose(keys[1, 7:], 0.6)
    np.testing.assert_allclose(keys[2, 7:], 1.2)


def test_pose_distance_and_no_retry():
    initial = np.array([0, 0, 0, 1, 0, 0, 0])
    raw = candidates()
    raw[-1, 1, 3:7] = [0, 1, 0, 0]
    raw[-2, 1, 3] = -1

    def ik(p):
        return np.ones(len(p), bool), np.zeros((len(p), 6))

    def clear(a, q):
        return np.ones(len(a), bool)

    keys, stats = planner.choose(raw, initial, ik, clear)
    assert stats["index"] == 2
    assert np.isclose(keys[1, 0], 0.2)
    assert planner.choose(raw[:0], initial, Mock(side_effect=AssertionError), clear)[0] is None
    assert planner.choose(raw, initial, ik, lambda a, q: np.zeros(len(a), bool))[0] is None


def test_no_extra_squeeze():
    c = candidates()[0]
    c[1, 7:9] = [0.02, -0.12]
    c[2, 7:] = 2 * c[1, 7:] - c[0, 7:]
    keys = P.keyframes(c)
    np.testing.assert_allclose(keys[0, 7:9], 0.6 + 2 / 3 * (np.array([0.02, -0.12]) - 0.6))
    arm = np.ones((3, 6))
    np.testing.assert_allclose(P.targets(2, arm, np.zeros(12), keys)[-1, 6:], c[2, 7:])
    np.testing.assert_allclose(P.targets(3, arm, np.ones(12), keys)[:, 6:], np.tile(c[2, 7:], (3, 1)))


def test_trim():
    t = np.arange(6)[:, None]
    pos = np.zeros((6, 3))
    pos[:, 0] = [0, 1, 2, 3, 3, 3]
    result = P.trim(t, pos, np.tile([1, 0, 0, 0], (6, 1)))
    np.testing.assert_array_equal(result.ravel(), [1, 2, 3, 5])


def test_asset_uses_mesh_frame_and_obb(tmp_path):
    mesh = trimesh.creation.box([0.05, 0.08, 0.03])
    mesh.apply_translation([0.003, 0, 0])
    C.asset(tmp_path, mesh)
    assert 'scale="1 1 1"' in (tmp_path / "urdf/coacd.urdf").read_text()
    info = C.K.read(tmp_path / "info/simplified.json")
    np.testing.assert_allclose(info["gravity_center"], [0.003, 0, 0], atol=1e-9)
    np.testing.assert_allclose(sorted(info["obb"]), [0.03, 0.05, 0.08])
    np.testing.assert_allclose(trimesh.load(tmp_path / "mesh/simplified.obj").bounds, mesh.bounds)


def test_moved():
    pose = np.array([0, 0, 0, 1, 0, 0, 0.0])
    assert not C.moved(pose, pose)
    assert C.moved(pose, pose + np.array([0.011, 0, 0, 0, 0, 0, 0]))
    changed = pose.copy()
    changed[3:] = Rotation.from_euler("z", 11, degrees=True).as_quat()[[3, 0, 1, 2]]
    assert C.moved(pose, changed)


@pytest.mark.parametrize("mode", ["no_plan", "motion", "moved", "held", "broke", "lost"])
def test_records_and_one_attempt(tmp_path, monkeypatch, mode):
    sc = SimpleNamespace(
        center0=np.zeros(3),
        mass_kg=0.1,
        target=np.zeros((1, 18)),
        info={"mesh": trimesh.creation.box()},
        reset=Mock(),
        set_friction=Mock(),
        set_mass=Mock(),
        set_gains=Mock(),
        step=Mock(),
        q=lambda: np.zeros((1, 18)),
        wrist_pose=lambda: (np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]])),
        finger_contacts=lambda: {
            f: {"fn": [8 if mode == "broke" else 1]} for f in ("thumb", "index", "middle")
        },
    )
    stages = []

    def position():
        z = 0.012 if mode == "moved" and stages else 0.0
        return np.array([[0, 0, z]]), np.eye(3)[None]

    sc.object_pose = position

    def snapshot(*args):
        return {
            0: dict(
                center_m=[0, 0, 0.14 if len(stages) == 4 else 0],
                wrist_m=[0, 0, 0.15],
                rotation=np.eye(3),
                clearance_mm=15.0,
                support=False,
                grip=mode != "lost" or sc.step.call_count < 15,
            )
        }

    monkeypatch.setattr(C.monitor, "snapshot", snapshot)

    def request(**msg):
        if "layout" in msg:
            return dict(keys=None if mode == "no_plan" else candidates()[0].tolist(), stats=dict(valid=100))
        stages.append(msg["stage"])
        if mode == "motion":
            return dict(failure="fail")
        return dict(targets=np.zeros((1, 18)).tolist())

    lay = dict(layout=0, shift_xy=np.zeros(2), yaw_deg=0, mu=0.5, mass_factor=1.0, threshold_N=4.0)
    row = C.execute(sc, tmp_path, lay, request, dict(base_to_wrist=np.eye(4)))
    assert row["outcome"] == mode
    assert row["n_attempts"] == int(mode not in ("motion", "no_plan"))
    assert stages == sorted(set(stages))
    sc.set_gains.assert_called_once_with()
    if mode in ("broke", "lost", "held"):
        assert row["lifted_10cm"] and row["hold"]["frames"] == 120 and len(row["force_N"]) == 132
    C.save(tmp_path / "result.json", row)


def test_refuse_local_gpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit, match="5090"):
        C.setup()


def test_planner_process_channel(tmp_path, monkeypatch):
    import sys

    stub = tmp_path / "stub.py"
    stub.write_text(
        "import json, socket, sys\n"
        "with socket.socket(fileno=int(sys.argv[2])) as sock, sock.makefile('rwb') as f:\n"
        "    for line in f:\n"
        "        f.write((json.dumps(json.loads(line))+'\\n').encode())\n"
        "        f.flush()\n"
    )
    monkeypatch.setattr(C.X, "DEFAULT_PYTHON", C.Path(sys.executable))
    monkeypatch.setattr(C, "PLANNER", stub)
    with C.planner(tmp_path) as ask:
        for i in range(3):
            assert ask(layout=i, ee=[0.0, 1.0]) == dict(layout=i, ee=[0.0, 1.0])


def test_report_counts_all_nine_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(C.subprocess, "call", Mock(side_effect=AssertionError))
    for oid in C.OBJECTS:
        for idx, reason in enumerate(("no_plan", "held", "broke")):
            row = dict(
                object=oid,
                layout=idx,
                stats=dict(valid=100, pre_ik=90, clear=60, grasp_ik=0 if not idx else 24),
                n_attempts=int(idx != 0),
                outcome=reason,
                hold=dict(held=bool(idx)),
                lifted_10cm=bool(idx),
            )
            C.save(tmp_path / oid / str(idx) / "result.json", row)
        assert C.launch(oid)
    C.report()
    summary = (tmp_path / "summary.md").read_text()
    assert "无损拿稳 3/9" in summary and "损伤 3/9" in summary and "6/9" in summary
    (tmp_path / C.OBJECTS[0] / "2/result.json").unlink()
    with pytest.raises(FileNotFoundError):
        C.results()


def test_six_files_pinned_no_mirror_override(tmp_path):
    (tmp_path / "bodex_util.py").write_bytes(b"unexpected version")
    for name in P.FILES:
        (tmp_path / name).touch()
    with pytest.raises(ValueError):
        P.fetch(tmp_path)


def test_unmodified_right_hand_interface(monkeypatch, tmp_path):
    import sys
    import types

    # 只用本地小型替身核对上游入参。不会调用 CUDA 或网络。
    orig = tmp_path / "upstream/bodex_util.py"
    orig.parent.mkdir()
    orig.write_text("def GraspSynthesizer(**kwargs): return kwargs\n")
    monkeypatch.setitem(P.FILES, "bodex_util.py", P.sha256(orig.read_bytes()).hexdigest())
    monkeypatch.setitem(sys.modules, "bodex", types.ModuleType("bodex"))
    monkeypatch.setitem(sys.modules, "bodex.util_file", SimpleNamespace(get_content_path=lambda: "unused"))
    monkeypatch.setattr(planner.subprocess, "check_output", lambda *a, **kw: C.X.backend.REV)
    C.save(tmp_path / "protocol.json", dict(solver=C.X.backend.REV))
    assert planner.generator(tmp_path) == dict(hand=4, hand_type="xhand", dof=12, num_grasp=100)


def test_arm_search_preserves_configured_steps():
    original = Mock()
    create = planner.arm_line_search(original)
    arm = SimpleNamespace(use_root_pose=False)
    root = SimpleNamespace(use_root_pose=True)
    steps = [0.1, 0.3, 0.7, 1.0]
    create(arm, steps, None)
    original.assert_called_with(arm, steps, (1., 1., 1.))
    for opt, scales in [(arm, [.1, 1., .1]), (root, None), (root, [.01, .1, .1])]:
        create(opt, steps, scales)
        original.assert_called_with(opt, steps, scales)


def test_arm_limit_adapter_preserves_other_limits(tmp_path):
    import xml.etree.ElementTree as ET

    src = tmp_path / "upstream"
    src.mkdir()
    common = '<joint name="base_link-base_link_inertia"><origin/></joint>'
    arm = '<joint name="arm"><origin/><axis xyz="0 0 1"/><limit lower="1" upper="2" velocity="3"/></joint>'
    fixed = "".join(f'<joint name="{n}"><origin/></joint>' for n in (
        "wrist_3-flange", "flange-tool0", "tool02Flange_fixed_joint", "Flange2hand_fixed_joint", "base_joint"
    ))
    local = tmp_path / "local.urdf"
    local.write_text("<robot>" + common + fixed + arm.replace('lower="1"', 'lower="-1"') + "</robot>")
    upstream = src / "robot.urdf"
    upstream.write_text('<robot>' + common + arm + '<joint name="arm_hand_joint"><origin/></joint></robot>')
    P.prepare_arm(src, tmp_path / "arm", local, local, np.eye(3), ["arm"])
    limit = ET.parse(tmp_path / "arm/robot.urdf").find("joint[@name='arm']/limit")
    assert limit.attrib == {"lower": "-1", "upper": "2", "velocity": "3"}
    assert ET.parse(upstream).find("joint[@name='arm']/limit").get("lower") == "1"
