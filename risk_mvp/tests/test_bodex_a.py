"""验证真实右手模型的变换、批次与汇总。无需启动仿真。"""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from risk_mvp.frontend import bodex_a as A

X = A.X


@pytest.mark.parametrize("mode", ["pinch", "tripod"])
def test_tip_fk_and_misalignment(tmp_path, monkeypatch, mode):
    root = Path(os.environ.get("BODEX_SRC", A.SOURCE))
    if not (root / A.HAND).is_file():
        pytest.skip("未安装 BODex_api")
    monkeypatch.setattr(A, "SOURCE", root)
    _, t, axes = X.backend.configure(root / "src/bodex/content", X.URDF, X.HAND_JOINTS, mode, tmp_path)
    raw = np.zeros((1, 1, 2, 19))
    raw[0, 0, :, :3] = [[0.03, 0.02, 0.04], [0.04, 0.03, 0.05]]
    raw[0, 0, :, 3:7] = Rotation.from_euler("xyz", [[0.6, 0.1, 0.4], [0.1, 0.5, 0.2]]).as_quat()[
        :, [3, 0, 1, 2]
    ]
    raw[0, 0, :, 7:] = np.stack([X.api.HAND_UPPER * 0.25, X.api.HAND_UPPER * 0.5])
    poses = X.backend.wrist_poses(raw, t, axes)
    p = next(X.ranked_plans(poses[0], [True], [[0.0]], [[0.0]], mode))
    (tmp_path / "screened").mkdir()
    np.savez(tmp_path / "candidates.npz", solution=raw)
    A.verify_poses(tmp_path / "screened", [p])
    result = A.K.read(tmp_path / "screened" / "frames.json")
    assert len(result) == 2 and max(v["mm"] for v in result) < 0.01
    p["pre"][0] += 0.005
    with pytest.raises(ValueError, match="未对齐"):
        A.verify_poses(tmp_path / "screened", [p])
    p["pre"][0] -= 0.005
    p["grasp"][8] += 0.1
    with pytest.raises(ValueError, match="未对齐"):
        A.verify_poses(tmp_path / "screened", [p])


def test_wrist_tracking():
    sc = SimpleNamespace(
        wrist_pose=lambda: (np.array([[0.004, 0.0, 0.0]]), np.array([[-1.0, 0.0, 0.0, 0.0]]))
    )
    mm, deg = X.tracking(sc, np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert mm[0] == pytest.approx(4.0) and deg[0] == pytest.approx(0.0)


def test_training_only_and_parallel(tmp_path, monkeypatch):
    from risk_mvp import scene

    assert len(A.CASES) == 3 and set(A.CASES) <= set(X.dataset99.split()["train"])
    monkeypatch.setattr(A, "OUT", tmp_path)
    monkeypatch.setattr(scene, "build", Mock())
    monkeypatch.setattr(scene, "build_platform", Mock())
    proc = Mock(return_value=SimpleNamespace(wait=lambda: 0))
    monkeypatch.setattr(A.subprocess, "Popen", proc)
    monkeypatch.setattr(A, "report", Mock())
    A.run()
    assert [c.args[0][-1] for c in proc.call_args_list] == list(A.CASES)
    A.report.assert_called_once()


def test_report_keeps_no_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "OUT", tmp_path)
    monkeypatch.setattr(X, "OUT", tmp_path / "grasp")
    for oid, mode in A.CASES.items():
        path = A.folder(oid)
        path.mkdir(parents=True)
        sample = dict(
            pre_wrist_mm=1.0,
            pre_wrist_deg=2.0,
            grasp_wrist_mm=3.0,
            grasp_wrist_deg=4.0,
            close_contacts=X.L.FINGER_SETS[mode]["fingers"],
            plan=dict(converged=True),
        )
        records = [
            dict(object=oid, layout=i, first=outcome, attempts=[sample] if i < 2 else [])
            for i, outcome in enumerate(("held", "broke", "no_plan"))
        ]
        A.K.save(path / "results.json", dict(records=records))
        A.K.save(
            path / "frames.json",
            [dict(layout=i, phase=phase, mm=0.0, deg=0.0) for i in (0, 1) for phase in ("pre", "grasp")],
        )
    A.report()
    output = (tmp_path / "summary.md").read_text()
    assert "拿稳 3/9" in output and "压坏 3" in output and "无有效抓姿 3" in output
