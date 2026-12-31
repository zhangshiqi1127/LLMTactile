"""数值动作和执行器的离线单元测试。无模型调用，无仿真。"""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import action_a as A, astra_action as M


def card():
    return dict(
        name="苹果",
        grams=200,
        size_mm_desc=[80.0, 70.0, 65.0],
        grade=3,
        confidence=0.98,
        attributes={"材质": "果蔬", **dict.fromkeys(M.censor_s.FLAGS, "否")},
    )


def response():
    return {
        name: dict(wrist_mm=[0, 0, z], wrist_wxyz=[1, 0, 0, 0], hand_rad=[0.5, 0.0, 0.2, 0.0] + [0.1 * j] * 8)
        for j, (name, z) in enumerate(zip(M.PHASES, [320, 116, 113, 110]))
    }


@pytest.mark.parametrize("kind", ["missing", "short", "nan", "force", "limit", "quaternion", "wrist"])
def test_invalid_no_fill(kind):
    raw = response()
    end = raw["grasp"]
    if kind == "missing":
        del raw["closing"]
    elif kind == "short":
        end["hand_rad"].pop()
    elif kind == "nan":
        end["hand_rad"][0] = np.nan
    elif kind == "force":
        end["forces"] = [1, 2]
    elif kind == "limit":
        end["hand_rad"][3] = 0.7
    elif kind == "quaternion":
        end["wrist_wxyz"] = [0] * 4
    else:
        end["wrist_mm"][2] = 260
    with pytest.raises(ValueError):
        M.decode(raw)


@pytest.mark.parametrize("valid", [True, False])
def test_one_query_per_measured_layout(tmp_path, monkeypatch, valid):
    ask = Mock(return_value=json.dumps(response()) if valid else "not an action")
    monkeypatch.setattr(A.V.S, "ask_json", ask)
    image = tmp_path / "photo.png"
    image.write_bytes(b"test")
    obs = dict(
        center=np.array([-0.5, -0.1, 0.24]),
        points=np.eye(3) * 0.011,
        height=0.011,
        threshold_N=1.0,
        yaw_deg=42,
        mu=0.2,
        mass_factor=1.02,
        plans=["secret"],
    )
    item = card()
    item.update(normal_N=4, damage_N=[2, 8], forces=[3, 4])
    item["attributes"]["private"] = "secret"
    for _ in range(2):
        result, error = A.request(tmp_path, 0, obs, item, image, set())
        assert (result is not None) == valid
        assert (error is None) == valid
    ask.assert_called_once()
    sent = ask.call_args.args[3]
    assert "threshold_N" not in sent and "yaw_deg" not in sent
    info = json.loads(sent.splitlines()[-1])
    assert info["points_mm"][0] == [11, 0, 0] and info["center_mm"] == [-500, -100, 240]
    assert set(info) == {
        "name",
        "mass_g",
        "size_mm_desc",
        "fragility_grade",
        "confidence",
        "attributes",
        "center_mm",
        "points_mm",
        "height_mm",
        "table_z_mm",
        "joints",
        "lower_rad",
        "upper_rad",
    }
    assert info["size_mm_desc"] == [80, 70, 65] and info["mass_g"] == 200
    assert info["height_mm"] == 11 and info["table_z_mm"] == 200
    assert info["fragility_grade"] == 3 and info["confidence"] == 0.98
    assert info["attributes"] == card()["attributes"] and "secret" not in sent
    with pytest.raises(ValueError, match="输入"):
        A.request(tmp_path, 0, obs, dict(item, grade=4), image, set())
    A.request(tmp_path, 1, obs, item, image, set())
    assert ask.call_count == 2
    obs["center"][0] -= 0.01
    with pytest.raises(ValueError, match="输入"):
        A.request(tmp_path, 0, obs, item, image, set())
    assert ask.call_count == 2


class Scene:
    def __init__(self, load):
        self.history = []
        self.target = np.zeros((3, 18))
        self.load = load
        self.mass_kg = 0.1
        self.robot = SimpleNamespace(get_link=lambda n: n)
        self.info = {"mesh": SimpleNamespace(vertices=np.zeros((1, 3)))}
        self.calls = 0

    def reset(self, center, yaw):
        self.centers, self.yaw = center, yaw

    def set_mass(self, values):
        pass

    def set_friction(self, values):
        pass

    def set_gains(self):
        pass

    def ik(self, pos, quat):
        self.calls += 1
        err = np.zeros((3, 6))
        if self.calls == 2:
            err[1, 4] = 0.15
        return np.hstack([pos, np.zeros_like(pos)]), err

    def step(self, command, ticks=1):
        self.target = command.copy()
        self.history.append(self.target.copy())

    def q(self):
        return self.target

    def wrist_pose(self):
        return self.target[:, :3], np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))

    def object_pose(self):
        if not self.history:
            return self.centers, np.stack([A.H.L.yaw_mat(deg) for deg in np.rad2deg(self.yaw)])
        return np.tile([-0.5, -0.1, 0.35], (3, 1)), np.tile(np.eye(3), (3, 1, 1))

    def finger_contacts(self):
        return dict(
            {f: dict(fn=np.array([self.load if f == "pinky" else 0.1, 0.1, 0.1])) for f in self.finger_link},
            table_robot_N=np.zeros(3),
        )


def test_no_force_feedback_and_no_retry(monkeypatch):
    monkeypatch.setattr(A.monitor, "contact_flags", lambda sc: (np.zeros(3, bool), {"pinky": np.ones(3)}))
    poses = M.decode(response())
    assert poses.shape == (4, 19)
    np.testing.assert_allclose(poses[:, 2], [0.32, 0.116, 0.113, 0.11])
    centers = np.tile([-0.5, -0.1, 0.25], (3, 1))
    lays = [dict(yaw_deg=a, mu=0.6, threshold_N=2.0, mass_factor=1.0) for a in [90, 240.5, 0]]
    choices = [(poses, None), (poses, None), (None, "invalid")]
    traces = []
    for load in (0.4, 5.0):
        sc = Scene(load)
        rows = A.execute(sc, lays, centers, centers, choices)
        np.testing.assert_allclose(sc.yaw, np.deg2rad([90, 240.5, 0]))
        assert sc.calls == 5
        assert rows[0]["outcome"] == ("held" if load < 2 else "broke")
        assert rows[1]["outcome"] == "ik" and rows[1]["error"] == "pregrasp"
        assert rows[2]["outcome"] == "invalid"
        assert len(rows[0]["hold"]["trace"]) == 120
        assert len(rows[0]["forces_N"][0]) == 5
        trace = np.stack(sc.history)
        np.testing.assert_allclose(trace[np.cumsum(A.TICKS), 0, 6:], poses[:, 7:])
        np.testing.assert_allclose(trace[-1, 0, 6:], poses[-1, 7:])
        assert trace[-1, 0, 2] == pytest.approx(0.41)
        assert np.all(trace[:, 2] == 0)
        np.testing.assert_array_equal(trace[A.TICKS[0], 1], trace[-1, 1])
        traces.append(trace)
    np.testing.assert_array_equal(*traces)


def test_scope_and_report(tmp_path, monkeypatch):
    assert set(A.CASES) <= set(A.data.split()["train"])
    assert A.N == 3 and len(A.CASES) == 3
    monkeypatch.setattr(A, "LEGACY", tmp_path)
    monkeypatch.setattr(A, "ROOT", tmp_path / "inputs_v2")
    for oid in A.CASES:
        rows = [dict(layout=i, outcome="invalid", frames=[], error="invalid") for i in range(3)]
        rows[0].update(outcome="held", hold={})
        A.save(tmp_path / oid / "results.json", dict(object=oid, seed=A.SEED, rows=rows))
    A.report()
    text = (tmp_path / "summary.md").read_text()
    assert "无损拿稳 3/9" in text and "原始输入" in text
    A.save(A.ROOT / "protocol.json", {})
    with pytest.raises(FileNotFoundError):
        A.report()
    assert (tmp_path / "summary.md").read_text() == text


def test_schedule_exact_nine_and_resume(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    image = tmp_path / "file"
    image.write_bytes(b"stub")
    files = dict.fromkeys(A.CASES, image)
    monkeypatch.setattr(A, "ROOT", tmp_path)
    monkeypatch.setattr(A.D.P, "require_5090", lambda: "test")
    monkeypatch.setattr(A.D, "mesh_path", lambda root, oid: image)
    items = {o: card() for o in A.CASES}
    monkeypatch.setattr(A.action_inputs, "views", lambda ids: (items, {}, files))
    monkeypatch.setattr(
        A.V.S,
        "codex_flags",
        lambda tool: {"--model", "--output-last-message", "--output-schema", "--sandbox", "--image", "-c"},
    )
    monkeypatch.setattr(A.scene, "build", Mock())
    monkeypatch.setattr(A.scene, "build_platform", Mock())
    monkeypatch.setattr(A.torch.cuda, "mem_get_info", lambda device: (30 * 2**30, 32 * 2**30))
    monkeypatch.setattr(
        A, "ProcessPoolExecutor", lambda max_workers, mp_context: ThreadPoolExecutor(max_workers)
    )
    ask = Mock(return_value=json.dumps(response()))
    monkeypatch.setattr(A.V.S, "ask_json", ask)

    def observe(*args):
        return [dict(layout=j) for j in range(3)], [
            dict(center=[-0.5, j * 0.01, 0.24], points=np.eye(3) * 0.04, height=0.04) for j in range(3)
        ]

    def execute(oid, lays, obs, decisions):
        assert len(decisions) == 3 and all(x[0].shape == (4, 19) for x in decisions)
        A.save(
            tmp_path / oid / "results.json",
            dict(
                seed=A.SEED,
                object=oid,
                rows=[dict(layout=j, error=None, outcome="no_lift", hold={}, frames=[]) for j in range(3)],
            ),
        )

    work = Mock(side_effect=execute)
    monkeypatch.setattr(A, "worker", work)
    monkeypatch.setattr(A, "observations", observe)
    A.run()
    A.run()
    assert "共享抓取前输入" in (tmp_path / "summary.md").read_text()
    assert ask.call_count == 9 and work.call_count == 3
    assert set(c.args[0] for c in work.call_args_list) == set(A.CASES)
