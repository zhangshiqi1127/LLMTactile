"""只用几何样例和替身。无需加载抓取策略、模型、GPU 或仿真器。"""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp import scene
from risk_mvp.frontend import hundred_k as run, hundred_k_geometry as geo, hundred_k_jobs as jobs
from risk_mvp.frontend.hundred_k_jobs import W, H, J, K, N, DEV, data

STAND = dict(lift=0.05, box=True, posts=[(0.0, 0.0, 0.05, 0.025)])
SOURCE = Path("tmp-cookie-review/frozen.py")


def test_scope():
    ids = jobs.train()
    assert len(set(ids)) == 59 and jobs.TOTAL == 2832
    assert not set(ids).intersection(data.split()["test"])
    assert data.CENTERED.intersection(ids) == {"ph_crisps", "h_small_cookie"}
    for oid in ("h_big_cookie", data.BOWL, "h_ss_webcam"):
        with pytest.raises(ValueError):
            jobs.plan_batch(None, oid)
        with pytest.raises(ValueError):
            jobs.simulate_batch(None, oid, DEV)
        with pytest.raises(ValueError):
            jobs.centered(oid, DEV[0])
    assert run.POSE_E_MODEL == "gpt-6.3-astra" and run.POSE_E_EFFORT == "ultra"


def test_block_gap():
    box = geo.Block(jobs.bounds(STAND))
    base = np.array([*scene.OBJECT_XY, scene.TABLE_TOP_Z])
    p = base + np.array(
        [[0, 0, 0.04], [0.030, 0, 0.04], [0, 0, 0.053], [0.07, 0, -0.002], [0.028, 0.029, 0.04]]
    )
    np.testing.assert_allclose(box.gap(p), [-0.010, 0.005, 0.003, -0.002, 0.005])
    assert box.vertical_gap(p[:1]) == pytest.approx(-0.010)
    assert box.vertical_gap(p[1:2]) == pytest.approx(0.040)
    assert box.vertical_gap(p[1:2], 0.006) == pytest.approx(-0.010)
    assert jobs.bounds(None) is None


def test_path_and_close(monkeypatch):
    # 合成手指从支座旁边下降，随后横向合拢进入支座。
    center = np.array([*scene.OBJECT_XY, scene.TABLE_TOP_Z + 0.04])
    obs = dict(
        center=center, points=np.array([[0, 0, 0.03], [0.01, 0, 0.03], [0, 0.01, 0.03], [0, 0, 0.04]])
    )
    original = Mock(return_value="plain")
    monkeypatch.setattr(geo.kin, "check", original)
    assert geo.Hull(obs).check(obs, {}) == "plain"
    obs["support_box"] = jobs.bounds(STAND)
    hull = geo.Hull(obs)

    class Finger:
        def body_points(self, q):
            return {"fake": np.array([[0.04 if np.all(q == 0) else 0.0, 0.0, 0.0]])}

    monkeypatch.setattr(geo.kin, "model", Finger)
    monkeypatch.setattr(geo.kin, "hand_fields", lambda p: (np.zeros(12), np.ones(12), ("thumb",)))
    monkeypatch.setattr(geo.kin, "close_ticks", lambda *a: 30)
    plan = dict(quat=[1, 0, 0, 0], offset=[0, 0, 0], finger_set="pinch")
    result = hull.check(obs, plan)
    assert result["gap_table_m"] == 0.015 and result["table_while_closing"]
    assert result["gap_closing_m"] < 0
    assert hull.check(obs, dict(plan, offset=[-0.04, 0.0, 0.0]))["predicted"] == "table"


def records(oid, successes):
    rows = []
    for n in range(N):
        label = "held" if n < successes else "never_touched"
        att = dict(plan=dict(offset=[0.0, 0.0, 0.12], finger_set="pinch"), outcome=label)
        rows.append(dict(layout=n, object=oid, first=label, final=label, attempts=[att], n_attempts=1))
    return rows


def test_centered_cache_never_uses_old_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "ROOT", tmp_path / "K")
    monkeypatch.setattr(jobs.archive, "PARENT", tmp_path / "E")
    monkeypatch.setattr(jobs, "CENTERED_ROOT", tmp_path / "J")
    seed = DEV[0]
    for oid in ("ph_crisps", "ds_new_14"):
        path = tmp_path / "E" / "cache" / oid / str(seed) / "action.json"
        J.save(path, dict(key="action", records=records(oid, 1)))
        folder = tmp_path / "J" / str(seed) / oid
        J.save(
            folder / "plans.json",
            dict(key="changed", policy=jobs.archive.PARENT_SHA, seed=seed, shift_xy=[[0, 0]] * 24),
        )
        J.save(
            folder / "results.json",
            dict(
                key="changed",
                policy=jobs.archive.PARENT_SHA,
                seed=seed,
                hold="sufficient",
                k=8,
                damage=False,
                records=records(oid, 2),
            ),
        )
        jobs.reuse(oid, seed, "action")
        jobs.reuse(oid, seed, "changed")
        target = tmp_path / "K" / "cache" / oid / str(seed)
        if oid in data.CENTERED:
            assert K.read(target / "changed.json")["source"] == "hundred-J"
            assert not (target / "action.json").exists()
        else:
            assert K.read(target / "action.json")["source"] == "hundred-E"
            assert not (target / "changed.json").exists()


def test_plan_and_execution_same_fixed_box(tmp_path, monkeypatch):
    oid = "h_small_cookie"
    origin = np.array([*scene.OBJECT_XY, scene.TABLE_TOP_Z + 0.055])
    eye = np.eye(3) * 0.01
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    monkeypatch.setitem(jobs.D.objects.CATALOG, oid, dict(stand=STAND))
    monkeypatch.setattr(W, "inputs", lambda name: ({oid: dict(mu=0.55)}, None))
    monkeypatch.setattr(W, "geometry", lambda *a: (eye, origin))
    monkeypatch.setattr(jobs, "reuse", lambda *a: None)
    monkeypatch.setattr(jobs.D.P, "require_5090", lambda: None)
    monkeypatch.setattr(data, "scene_assets", lambda *a: nullcontext())
    monkeypatch.setattr(H, "threshold_range", lambda o: (8, 20))
    monkeypatch.setattr(J.T, "check_scene", lambda *a: None)
    read = K.read
    monkeypatch.setattr(K, "read", lambda path: {} if path.name == "tactile_layout.json" else read(path))
    views = []

    def candidates(obs):
        np.testing.assert_allclose(obs["support_box"], jobs.bounds(STAND))
        assert "object" not in obs and "seed" not in obs
        views.append(obs["center"])
        return [
            (dict(finger_set="pinch", offset=[i * 0.001, 0.01, 0.13], quat=[1, 0, 0, 0]), i)
            for i in range(4)
        ]

    monkeypatch.setattr(H, "load_policy", lambda p: NS(candidates=candidates))

    def runner(name, lays, **kwargs):
        assert kwargs == dict(backend="gpu", hold="sufficient", hold_k=8, damage=False)
        sc = NS(center0=origin, scene=Mock(), info=dict(stand=STAND), stand=[1])
        return NS(hull=eye, centers=W.centers(origin, lays), lays=lays, sc=sc)

    monkeypatch.setattr(H, "SimRunner", runner)
    seen = []

    def evaluate(name, policy, lays, state, seed):
        np.testing.assert_allclose(state.centers, np.tile(origin, (N, 1)))
        assert H.MAX_ATTEMPTS == 1 and H.hold_forces is J.pose_force
        seen.append(lays[0]["yaw_deg"])
        return records(oid, 12)

    monkeypatch.setattr(H, "evaluate_object", evaluate)
    folder = tmp_path / "v1"
    jobs.plan_batch(folder, oid)
    jobs.simulate_batch(folder, oid, DEV)
    assert len(views) == 48 and len(set(seen)) == 2 and np.std(views, axis=0).min() > 0
    for seed in DEV:
        key = K.read(folder / str(seed) / oid / "plans.json")["key"]
        assert K.read(tmp_path / "cache" / oid / str(seed) / (key + ".json"))["source"] == "v1"


def test_full_editor_feedback_and_resume(tmp_path, monkeypatch):
    assert K.digest(SOURCE) == jobs.archive.PARENT_SHA
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "EDITOR", tmp_path / "editor")
    monkeypatch.setattr(run, "SEED", tmp_path / "seed.py")
    run.SEED.write_text(geo.adapt(SOURCE.read_text()))
    J.save(tmp_path / "protocol.json", {})
    ref = {o: dict(held=10) for o in jobs.train()}
    edits = []
    batches = []

    def edit(args, stdout, **kw):
        assert args == ["bash", str(run.LAUNCH), "edit"]
        stdout.write("codex_agent.sh: model gpt-6.3-astra, reasoning effort ultra\n")
        history = K.read(run.EDITOR / "history.json")
        assert history["train"] == jobs.train()
        assert set(K.read(run.EDITOR / "best.json")) == set(ref)
        n = history["next_round"]
        if n == 1:
            assert history["current"] == "hundred-E v5"
        assert len(batches) == (n - 1) * 118
        edits.append(n)
        path = run.EDITOR / "policy.py"
        path.write_text(path.read_text() + f"\nrevision={n}\n")
        (run.EDITOR / "notes.txt").write_text(str(n))

    def results(folder, oid, seed):
        batches.append((folder, oid, seed))
        rows = records(oid, 10 if folder.name == "v2" else 9)
        return rows, [dict(needs=[1] * 4)] * N, "hundred-E" if seed == DEV[0] else folder.name

    monkeypatch.setattr(W, "results", results)
    monkeypatch.setattr(run.E.subprocess, "run", edit)
    monkeypatch.setattr(jobs, "evaluate", lambda *a: None)
    run.optimize(2, 3, ref)
    run.optimize(2, 3, ref)
    assert edits == [1, 2, 3, 4] and len(set(batches)) == 4 * 118
    pose = K.read(tmp_path / "pose.json")
    assert pose["round"] == 2 and pose["train"] == jobs.train()
    assert K.read(tmp_path / "rounds/v2/feedback.json")["reused"] == 1416
    assert pose["sha256"] == K.digest(tmp_path / "frozen.py")


def test_reference_uses_only_training_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.archive, "PARENT", tmp_path)
    old = dict(held=1, counts={"held": 1, "never_touched": 47})
    J.save(
        tmp_path / "rounds/v5/feedback.json",
        dict(sha=jobs.archive.PARENT_SHA, round=5, objects={oid: old for oid in W.train()}),
    )
    inspected = []

    def centered(oid, seed):
        inspected.append((oid, seed))
        return dict(picks=[dict(needs=[1] * 4)] * N), dict(records=records(oid, 9))

    monkeypatch.setattr(jobs, "centered", centered)
    ref = run.reference()
    assert len(ref) == 59 and set(ref) == set(jobs.train())
    assert set(inspected) == {(o, s) for o in ("ph_crisps", "h_small_cookie") for s in DEV}
    assert sum(o["held"] for o in ref.values()) == 57 + 2 * 18


def test_priority_queue(monkeypatch, tmp_path):
    def queue(path, cpu, gpu):
        assert path == tmp_path and (cpu, gpu) == (14, 7)
        assert (
            W.ROOT == jobs.ROOT
            and W.plan_batch == jobs.plan_batch
            and W.simulate_batch == jobs.simulate_batch
        )
        assert set(W.train()) == set(jobs.train())
        assert set(W.train()[:4]) == {"h_small_cookie", "ph_crisps", "ds_new_14", "ds_bread_sesame_ring"}

    monkeypatch.setattr(W, "evaluate", queue)
    jobs.evaluate(tmp_path, 14, 7)
    assert len(W.train()) == 60
