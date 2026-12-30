"""单碗交接检查。仅使用临时文件与替身，不运行真实策略或仿真。"""
import ast
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from risk_mvp.frontend import hundred_h as X


@pytest.fixture
def root(tmp_path, monkeypatch):
    base = tmp_path / "G" / "rounds" / "v3"
    base.mkdir(parents=True)
    src = base / "policy.py"
    src.write_text(
        """def propose_local(s,p): return ['original']
def propose_general(s): return ['base']
def cost(s,p,source,d): return 42
def plan(obs): pass
def candidates(obs): pass
"""
    )
    version = X.K.digest(src)
    X.J.save(base / "version.json", dict(sha=version))
    X.J.save(
        base / "feedback.json",
        dict(
            sha=version,
            round=3,
            objects={X.OID: dict(held=18, counts=dict(held=18, no_lift=30)), X.A.CHINA: dict(blocked=True)},
        ),
    )
    monkeypatch.setattr(X, "PARENT", base)
    monkeypatch.setattr(X, "ROOT", tmp_path / "H")
    monkeypatch.setattr(X, "EDITOR", X.ROOT / "editor")
    return X.ROOT


def test_only_current_plastic_version(root):
    sha, info = X.parent()
    assert info["held"] == 18 and "blocked" not in info
    assert not X.reuse(X.OID, 61001, "g-old")
    with pytest.raises(ValueError):
        X.simulate(root, X.A.CHINA, 61001)
    with pytest.raises(ValueError):
        X.reuse("h_big_cookie", 61002, "bad")
    with pytest.raises(ValueError):
        X.simulate(root, X.OID, 7002)
    (X.PARENT / "policy.py").write_text("changed")
    with pytest.raises(ValueError, match="版本"):
        X.parent()


def test_branch_scope(root):
    for text in ("def propose_general(s): pass", "x=0", "def cost(*x): pass", "def h_bad():\n global z"):
        with pytest.raises(ValueError):
            X.validate_patch(X.INITIAL + "\n" + text)
    text = X.INITIAL.replace("yield from g_local(search, patches)", 'yield "changed"').replace(
        'return g_cost(search, p, "local", diagnostic)', "return 1"
    )
    X.validate_patch(text)
    # 仅用上述常数替身检查组合后调用的是哪条分支。
    scope = {}
    exec((X.PARENT / "policy.py").read_text() + X.BRIDGE + text + X.ADAPTER, scope)
    s = NS()
    assert list(scope["propose_local"](s, [])) == ["original"]
    assert scope["cost"](s, None, "local", {}) == 42
    assert list(scope["propose_local"](s, [1])) == ["changed"]
    assert scope["cost"](s, None, "local", {}) == 1
    assert scope["cost"](s, None, "general", {}) == 42
    assert scope["propose_general"](s) == ["base"]


def test_only_two_cpu_gpu_batches(root, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    dispatched = []

    def inputs(o):
        assert o == X.OID
        for seed in X.DEV:
            yield seed, [dict(layout=i) for i in range(24)], [dict(i=i) for i in range(24)]

    def dispatch(d, o, s):
        dispatched.append((o, s))

    monkeypatch.setattr(
        X.jobs, "ProcessPoolExecutor", lambda max_workers, mp_context: ThreadPoolExecutor(max_workers)
    )
    monkeypatch.setattr(X.jobs.scene, "build", Mock())
    monkeypatch.setattr(X.jobs.scene, "build_platform", Mock())
    monkeypatch.setattr(X.jobs.D.P, "require_5090", lambda: None)
    monkeypatch.setattr(X.jobs, "observations", inputs)
    monkeypatch.setattr(X.jobs, "plan_one", Mock(side_effect=lambda d, x: x))
    monkeypatch.setattr(X.jobs, "assemble", lambda *args: "test")
    monkeypatch.setattr(X, "simulate", dispatch)
    X.evaluate(root, 4, 2)
    assert X.jobs.plan_one.call_count == 48
    assert set(dispatched) == {(X.OID, s) for s in X.DEV}
    assert X.A.CHINA in X.jobs.IDS
    assert X.jobs.ROOT != X.ROOT


def test_summary_old_new_and_resume(root, monkeypatch):
    calls = []

    def editor(args, stdout, **kw):
        stdout.write("codex_agent.sh: model gpt-6.3-astra, reasoning effort ultra\n")
        h = X.K.read(X.EDITOR / "history.json")
        n = h["next_round"]
        calls.append(n)
        if n == 1:
            assert h["current"] == "G-v3"
            assert X.K.read(X.EDITOR / "best.json") == dict(held=18, counts=dict(held=18, no_lift=30))
        if n == 3:
            (X.EDITOR / "STOP").write_text("done")
            return
        local = X.EDITOR / "local.py"
        local.write_text(local.read_text() + f"\ndef h_test{n}(): return {n}\n")
        (X.EDITOR / "notes.txt").write_text("仅替身")

    def evaluate(folder, cpu, gpu):
        if X.evaluate.call_count == 2:
            raise RuntimeError("模拟中断")
        for seed in X.DEV:
            rows = []
            audit = dict(selected=0, proposals=[dict(source="local", score=1)])
            a = dict(point=[0.08, 0, 0.01], normal_in=[1.0, 0.0, 0.0])
            b = dict(point=[0.085, 0, 0.0], normal_in=[-1.0, 0.0, 0.0])
            for i in range(24):
                outcome = "held" if i < 9 else "no_lift"
                att = dict(first_loss=(None, None), outcome=outcome, plan={"finger_set": "pinch"})
                phase = dict(thumb=a, index=b)
                num = 11 if folder.name == "v1" else 13
                gap = 0.001 if i < num else -0.0005
                frame = dict(
                    center_m=[0.0, 0.0, 0.3],
                    rotation=np.eye(3).tolist(),
                    wrist_m=[0.0, 0.0, 0.4],
                    clearance_mm=gap * 1000,
                    grip=True,
                    support=False,
                )
                check = X.hold.summarize(frame, frame, [frame] * 120)
                rows.append(
                    dict(
                        layout=i,
                        object=X.OID,
                        first=outcome,
                        final=outcome,
                        n_attempts=1,
                        attempts=[att],
                        contacts={k: phase for k in X.G.contacts.PHASES},
                        hold_check=check,
                    )
                )
            X.J.save(
                X.jobs.batch_folder(folder, X.OID, seed) / "plans.json",
                dict(
                    key=folder.name,
                    plans=[{}] * 24,
                    picks=[dict(needs=[1.0] * 4)] * 24,
                    audits=[audit] * 24,
                ),
            )
            X.J.save(
                X.ROOT / "cache" / X.OID / str(seed) / (folder.name + ".json"),
                dict(key=folder.name, source=folder.name, records=rows),
            )

    monkeypatch.setattr(X.subprocess, "run", editor)
    monkeypatch.setattr(X, "evaluate", Mock(side_effect=evaluate))
    with pytest.raises(RuntimeError, match="中断"):
        X.optimize(2, 2)
    assert not (root / "selected.json").exists()
    X.optimize(2, 2)
    X.optimize(2, 2)
    selected = X.K.read(root / "selected.json")
    assert selected["old_held"] == 18 and selected["held"] == selected["local_held"] == 26
    assert X.K.read(root / "rounds/v2/feedback.json")["no_lift_pass"] == 8
    assert selected["round"] == 2 and calls == [1, 2, 3] and X.evaluate.call_count == 3
    assert X.parent()[0] == selected["parent"]
    assert ast.parse((root / "candidate.py").read_text())
