"""离线检查。用替身验证全量迭代、分批复用和冻结，不调用模型或仿真。"""
from contextlib import nullcontext
import os
import subprocess
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from risk_mvp.frontend import hundred_e as E, hundred_e_jobs as W

J, K = E.J, E.K


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "ROOT", tmp_path)
    monkeypatch.setattr(W, "ROOT", tmp_path)
    monkeypatch.setattr(E, "EDITOR", tmp_path / "editor")
    return tmp_path


def test_c_source_and_training_only():
    assert E.start_hash() == "b06f6aa8f687ff22bd7175873883944c9b6eeb3b07b0f84474cf97c5ad588a00"
    assert E.H.file_md5(E.C_POLICY) == "f67c255ae02288acda500e8177670ee0"
    assert len(W.train()) == 60 and E.TOTAL == 2880
    assert set(W.train()).isdisjoint(W.G.split()["test"])
    for oid in ("h_clear_water_bottle_full", "h_big_cookie", "h_ss_webcam"):
        with pytest.raises(ValueError, match="留出"):
            W.inputs(oid)


def test_model_only_for_e(root):
    cmd = root / "codex"
    cmd.write_text('#!/bin/sh\necho "$@"\n')
    cmd.chmod(0o755)
    for flags, model, effort in [
        ([], "gpt-6-astra", "medium"),
        (["--hundred-e"], "gpt-6.3-astra", "ultra"),
    ]:
        run = subprocess.run(
            ["bash", "risk_mvp/codex_agent.sh", *flags, "test"],
            capture_output=True,
            text=True,
            check=True,
            env=dict(os.environ, PATH=f"{root}:{os.environ['PATH']}"),
        )
        assert f'exec --model {model} -c model_reasoning_effort="{effort}" test' in run.stdout
    subprocess.run(["bash", "-n", str(E.LAUNCH)], check=True)


def test_no_subset_or_local_run(monkeypatch):
    monkeypatch.setattr("sys.argv", ["hundred_e", "--cpu", "2", "--gpu", "1", "--objects", "ph_apple"])
    with pytest.raises(SystemExit) as invalid:
        E.main()
    assert invalid.value.code == 2
    monkeypatch.setattr("sys.argv", ["hundred_e", "--cpu", "2", "--gpu", "1"])
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit, match="5090"):
        E.main()


def test_no_unchanged_rounds(root):
    src = root / "policy.py"
    src.write_text(E.C_POLICY.read_text() + "\n# nothing changed\n")
    with pytest.raises(ValueError, match="重复"):
        E.check_edit(src, [])
    src.write_text(E.C_POLICY.read_text() + "\nitem='h_small_cookie'\n")
    with pytest.raises(ValueError, match="物体编号"):
        E.check_edit(src, [])
    with pytest.raises(ValueError, match="迭代"):
        E.freeze([dict(sha="only")])


def test_dual_seed_one_scene_and_exact_cache(root, monkeypatch):
    oid = W.train()[0]
    eye = np.eye(3)
    calls = []
    origin = np.array([0.0, 0.0, 0.1])
    monkeypatch.setattr(W, "inputs", lambda o: ({oid: {"mu": 0.48}}, None))
    monkeypatch.setattr(W, "geometry", lambda *a: (eye, origin))
    monkeypatch.setattr(W.D.P, "require_5090", lambda: None)
    monkeypatch.setattr(W.G, "scene_assets", lambda *a: nullcontext())
    monkeypatch.setattr(W.H, "threshold_range", lambda o: (8, 20))
    monkeypatch.setattr(J.T, "check_scene", lambda *a: None)
    original = K.read
    monkeypatch.setattr(K, "read", lambda p: {} if p.name == "tactile_layout.json" else original(p))
    shift = [0.0]

    def candidates(obs):
        return [
            (
                dict(
                    finger_set="tripod",
                    offset=np.array([shift[0] + n * 0.001, 0.01, 0.13]),
                    quat=[1, 0, 0, 0],
                ),
                v,
            )
            for n, v in enumerate([1.0, 2.0, float("inf"), 4.0])
        ]

    monkeypatch.setattr(W.H, "load_policy", lambda p: NS(candidates=candidates))

    def runner(o, lays, **kw):
        assert kw == dict(backend="gpu", hold="sufficient", hold_k=8, damage=False)
        sc = NS(center0=origin, scene=Mock())
        state = NS(hull=eye, centers=W.centers(origin, lays), lays=lays, sc=sc)

        def run(plans):
            assert W.H.MAX_ATTEMPTS == 1 and len(plans) == 24
            calls.append(state.lays[0]["yaw_deg"])
            return {
                i: dict(
                    lift_m=0.05,
                    hold_contact_frac=dict(thumb=1, index=1, middle=1),
                    pre_touch=False,
                    first_loss=(None, None),
                    forces_used=p["forces"],
                )
                for i, p in plans.items()
            }

        state.run = run
        return state

    construct = Mock(side_effect=runner)
    monkeypatch.setattr(W.H, "SimRunner", construct)
    d = root / "v1"
    W.plan_batch(d, oid)
    assert W.missing(d, oid) == list(E.DEV)
    W.simulate_batch(d, oid, E.DEV)
    assert construct.call_count == 1 and len(set(calls)) == 2
    for seed in E.DEV:
        rows, picks, source = W.results(d, oid, seed)
        assert source == "v1" and len(rows) == 24 and picks[0]["needs"][2] is None
        assert all(r["first"] == "held" for r in rows)
    W.plan_batch(root / "v2", oid)
    assert not W.missing(root / "v2", oid)
    shift[0] = 0.0000001
    W.plan_batch(root / "v3", oid)
    assert W.missing(root / "v3", oid) == list(E.DEV)
    W.simulate_batch(root / "v3", oid, E.DEV[:1])
    assert W.missing(root / "v3", oid) == [E.DEV[1]]


def fake_results(directory, oid, seed):
    held = {"v1": 10, "v2": 15, "v3": 12, "v4": 11}[directory.name]
    rows = []
    for n in range(E.N):
        label = "held" if n < held else "pre_touch"
        att = dict(plan=dict(offset=[0.01, 0, 0.12], finger_set="tripod"), outcome=label)
        rows.append(dict(attempts=[att], object=oid, layout=n, first=label, final=label, n_attempts=1))
    W.validate_rows(rows, oid)
    return rows, [dict(needs=[None] * 4)] * E.N, directory.name


def test_editor_workflow_and_resume(root, monkeypatch):
    issued = []
    evaluated = []

    def edit(args, stdout, **kw):
        assert args == ["bash", str(E.LAUNCH), "edit"]
        stdout.write(
            "codex_agent.sh: model gpt-6.3-astra, reasoning effort ultra\nmodel: gpt-6.3-astra\nreasoning effort: ultra\n"
        )
        entry = K.read(E.EDITOR / "history.json")
        assert entry["train"] == W.train()
        v = entry["next_round"]
        issued.append(v)
        src = E.EDITOR / "policy.py"
        if v == 1:
            assert K.digest(src) == E.start_hash()
        else:
            assert set(K.read(E.EDITOR / "last.json")) == set(W.train())
            assert entry["current"] == (1 if v == 2 else 2)
        src.write_text(src.read_text() + f"\nIMPROVEMENT = {v}\n")
        (E.EDITOR / "notes.txt").write_text("调整几何计算")

    def evaluate(directory, cpu, gpu):
        evaluated.append(directory.name)
        if len(evaluated) == 2:
            raise RuntimeError("模拟中断")

    monkeypatch.setattr(E.subprocess, "run", edit)
    monkeypatch.setattr(W, "results", fake_results)
    monkeypatch.setattr(W, "evaluate", evaluate)
    with pytest.raises(RuntimeError, match="中断"):
        E.optimize(4, 2)
    assert not (root / "pose.json").exists()
    E.optimize(4, 2)
    E.optimize(4, 2)
    assert issued == [1, 2, 3, 4] and evaluated == ["v1", "v2", "v2", "v3", "v4"]
    pose = K.read(root / "pose.json")
    assert pose["round"] == 2 and pose["dev_held"] == [900, 900]
    assert pose["sha256"] == K.digest(root / "frozen.py") == K.digest(root / "rounds/v2/policy.py")
    assert "1800/2880" in (root / "summary.md").read_text()


def test_incomplete_feedback_cannot_freeze(root, monkeypatch):
    (root / "policy.py").write_text("pass")
    J.save(root / "version.json", dict(sha=K.digest(root / "policy.py")))
    monkeypatch.setattr(W, "results", fake_results)
    with pytest.raises(ValueError, match="缺失"):
        W.validate_rows([], W.train()[0])
    monkeypatch.setattr(W, "results", lambda d, o, s: ([], [], "x"))
    monkeypatch.setattr(E.np, "median", lambda v: 0.0)
    with pytest.raises(ValueError, match="60"):
        E.summarize(root, [])
    assert not (root / "frozen.py").exists()


def test_no_silent_downgrade(root, monkeypatch):
    def wrong(args, stdout, **kw):
        stdout.write(
            "codex_agent.sh: model gpt-6.3-astra, reasoning effort ultra\nreasoning effort: medium\n"
        )

    monkeypatch.setattr(E.subprocess, "run", wrong)
    with pytest.raises(ValueError, match="强度"):
        E.snapshot(root, [])
    assert not (root / "version.json").exists()


def test_schedule_every_object(root, monkeypatch):
    # 只测试任务派发，CPU 和显卡进程均替换为空操作。
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(
        W, "ProcessPoolExecutor", lambda max_workers, mp_context: ThreadPoolExecutor(max_workers)
    )
    monkeypatch.setattr(W.scene, "build", Mock())
    monkeypatch.setattr(W.scene, "build_platform", Mock())
    ids = W.train()
    ready = set()
    calls = {}

    def missing(folder, oid):
        if oid == ids[0]:
            return []
        if oid in ready:
            return [] if oid == ids[1] else [E.DEV[1]]
        return list(E.DEV)

    def simulate(folder, oid, seeds):
        calls[oid] = seeds

    monkeypatch.setattr(W, "missing", missing)
    monkeypatch.setattr(W, "plan_batch", lambda folder, oid: ready.add(oid))
    monkeypatch.setattr(W, "simulate_batch", simulate)
    W.evaluate(root, 4, 3)
    assert ready == set(ids[1:])
    assert calls == {o: [E.DEV[1]] for o in ids[2:]}
