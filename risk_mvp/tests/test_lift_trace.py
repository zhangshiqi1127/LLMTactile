"""用逐帧替身核对提起与保持的时间轴，不启动模型或仿真。"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from risk_mvp.baselines import lift_trace as L
from risk_mvp.baselines.robustdexgrasp import evaluate, protocol


class Recorder:
    def __init__(self):
        self.forces, self.gap, self.support = [], [], []

    def sample(self, check=False):
        t = len(self.forces)
        self.forces.append(np.full((2, 5), t))
        if check:
            self.gap.append(np.array([t / 1000, 0.01]))
            self.support.append(np.array([t < 8, False]))


def test_frozen_evaluation_only(monkeypatch, tmp_path):
    rec = Recorder()
    for _ in range(5):
        rec.sample()
    env = SimpleNamespace(rec=rec, valid=np.array([True, False]))

    def lift(batch, action):
        for i in range(240):
            batch.rec.sample(i >= 119)
        return "unchanged"

    steps = evaluate.steps

    def rollout(batch, model, seed, evaluate):
        assert evaluate
        return steps.lift(batch, None)

    monkeypatch.setattr(evaluate.steps, "lift", lift)
    monkeypatch.setattr(evaluate.steps, "rollout", rollout)
    assert evaluate.recorded_rollout(env, None, tmp_path) == "unchanged"
    assert evaluate.steps.lift is lift and rec.sample == Recorder.sample.__get__(rec)
    assert len(rec.gap) == 121 and len(rec.forces) == 245
    data = L.timeline(
        tmp_path, 0, np.array(rec.forces)[:, 0], np.array(rec.gap)[:, 0], np.array(rec.support)[:, 0]
    )
    np.testing.assert_array_equal(data["support"][:4], [True, True, True, False])
    np.testing.assert_allclose(data["gap"], np.arange(5, 245) / 1000)
    with np.load(tmp_path / "lift.npz") as f:
        assert set(f["layout"]) == {0} and int(f["hz"]) == 60


def test_partial_lift_and_legacy(tmp_path):
    assert L.timeline(tmp_path, 3, [], [], []) is None
    rec = Recorder()
    t = L.LiftTrace(rec)
    for _ in range(6):
        t.tick(False)
    L.save(tmp_path, t.rows([0], [3]))
    assert len(rec.gap) == len(rec.support) == 0
    with np.load(tmp_path / "lift.npz") as f:
        np.testing.assert_array_equal(f["force_index"], np.arange(6))
        np.testing.assert_array_equal(f["layout"], np.full(6, 3))
    with pytest.raises(ValueError):
        L.timeline(tmp_path, 3, np.ones((240, 5)), np.ones(121), np.ones(121))
    with pytest.raises(ValueError):
        t.tick(True)


def test_only_extra_logging_changes_on_resume(tmp_path):
    stamp = dict(seed=8002, files={"x.py": "new", "controller": "same", "lift_trace.py": "recorder"})
    file = tmp_path / "protocol.json"
    file.write_text(json.dumps(dict(seed=8002, files={"x.py": "old", "controller": "same"})))
    original = file.read_bytes()
    assert L.protocol_path(tmp_path, stamp, "files", {"x.py": "old"}).name == "lift_protocol.json"
    assert file.read_bytes() == original
    with pytest.raises(ValueError):
        L.protocol_path(tmp_path, dict(stamp, seed=8001), "files", {"x.py": "old"})
    stamp["files"]["controller"] = "changed"
    with pytest.raises(ValueError):
        L.protocol_path(tmp_path, stamp, "files", {"x.py": "old"})


def test_early_loss_visible_without_changing_score(tmp_path):
    recorder = Recorder()
    recorder.sample()
    log = L.LiftTrace(recorder)
    for t in range(120):
        log.tick(t == 119)
        if t in (32, 33, 34):
            recorder.forces[-1][0] = 0
    for _ in range(120):
        recorder.sample(True)
    L.save(tmp_path, log.rows([0, 1]))
    f, g, s = map(np.asarray, (recorder.forces, recorder.gap, recorder.support))
    assert f.shape == (241, 2, 5) and g.shape == s.shape == (121, 2)
    np.testing.assert_allclose(g[:, 0], np.arange(120, 241) / 1000)
    assert all(r["safe"] for r in protocol.summarize(f, [999, 999], g, s, np.ones(2, bool)))
    trace = L.timeline(tmp_path, 0, f[:, 0], g[:, 0], s[:, 0])
    assert not trace["forces"][32:35].any()
    f[32, 0, 0] += 5
    with pytest.raises(ValueError):
        L.timeline(tmp_path, 0, f[:, 0], g[:, 0], s[:, 0])
