"""小规模离线接口测试，不运行真实策略、模型或仿真。"""
import ast
from unittest.mock import Mock
import numpy as np
import pytest

from risk_mvp.frontend import hundred_g as X, local_search as L

G = X.G


def test_parent_and_local_branch():
    code = X.seed_source()
    tree = ast.parse(code)
    defs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {
        "propose_general",
        "propose_local",
        "local_options",
        "cost",
        "plan",
        "candidates",
    } <= defs.keys()
    assert "pairs" in [arg.arg for arg in defs["local_options"].args.kwonlyargs]
    assert "inclined=True" in ast.get_source_segment(code, defs["propose_local"])
    assert not any(o in code for o in X.IDS)
    assert "offset / 0.02" not in ast.get_source_segment(code, defs["cost"])
    assert X.K.read(X.PARENT / "feedback.json")["held"] == 2237


def test_diagnostic_contact_is_not_rank(monkeypatch):
    obs = dict(points=np.zeros((5, 3)), center=np.zeros(3))
    contacts = {
        "thumb": dict(point=[0.04, 0.0, 0.02], normal_in=[1.0, 0, 0], tick=1),
        "index": dict(point=[0.045, 0.0, 0.01], normal_in=[-1.0, 0, 0], tick=3),
    }
    monkeypatch.setattr(
        L.kin,
        "check",
        lambda *a, **kw: dict(
            touch=contacts,
            predicted="ok",
            never_touched=[],
            descend_touch_bodies=[],
            table_while_closing=False,
            gap_table_m=0.01,
            gap_closing_m=0.005,
        ),
    )
    monkeypatch.setattr(L.grasp_need, "grasp_need", lambda *args: float("inf"))
    v = L.inspect_plan(obs, {})
    assert v["opposing_pairs"] == ["thumb:index"] and v["static_need"] is None
    assert v["reasons"] == ["no_static_balance"]


def test_independent_generation_and_audit(monkeypatch):
    monkeypatch.setattr(L.local_regions, "regions", lambda obs: [dict(span=0.0015)])
    monkeypatch.setattr(L, "inspect_plan", lambda *args: dict(reasons=[], static_need=1.5))

    def plan(i):
        return dict(offset=[0.04, 0, 0.12 + i / 1000], quat=[1, 0, 0, 0], finger_set="pinch")

    def local(search, patches):
        assert patches[0]["span"] < 0.003
        return [plan(1), plan(2)]

    def general(search):
        return [plan(i) for i in range(3, 14)]

    def cost(search, p, source, info):
        return 5.0 if source == "local" else 1.0

    ranked, d = L.evaluate({}, None, local, general, cost)
    assert len(ranked) == 8 and len(d["proposals"]) == 13
    assert d["proposals"][d["selected"]]["source"] == "general"
    assert any("rank" in c for c in d["proposals"] if c["source"] == "local")
    ranked, d = L.evaluate({}, None, local, general, lambda s, p, source, info: -cost(s, p, source, info))
    assert d["proposals"][d["selected"]]["source"] == "local"
    assert d["proposals"][d["selected"]]["plan"] == ranked[0][0]


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "ROOT", tmp_path)
    monkeypatch.setattr(G, "ROOT", tmp_path)
    monkeypatch.setattr(X, "EDITOR", tmp_path / "editor")
    return tmp_path


def execute_fake(directory, oid, seed, local=10, held=16):
    """故意保留若干跨口拿稳，检查它们不会被算成局部夹持。"""
    pair = dict(
        thumb=dict(point=[0.04, 0, 0.02], normal_in=[1.0, 0, 0], fn=1.0),
        middle=dict(point=[0.046, 0, 0.01], normal_in=[-1.0, 0, 0], fn=1.0),
    )
    audit = dict(regions=[{}], proposals=[dict(source="local", score=1.0, status="selected")], selected=0)
    path = G.batch_folder(directory, oid, seed)
    key = directory.name
    X.J.save(
        path / "plans.json",
        dict(key=key, plans=[{}] * 24, picks=[dict(needs=[1] * 4)] * 24, audits=[audit] * 24),
    )
    rows = []
    for i in range(24):
        label = "held" if i < held else "lost_lift"
        att = dict(
            outcome=label,
            plan=dict(finger_set="tripod"),
            first_loss=[None, None],
            lift_m=0.04,
            approach_shift_mm=0.2,
            close_shift_mm=1.2,
        )
        rows.append(
            dict(
                object=oid,
                layout=i,
                attempts=[att],
                first=label,
                final=label,
                n_attempts=1,
                contacts={"close": pair, "lift": pair, "hold": pair if i < local else {}},
            )
        )
    X.J.save(
        G.ROOT / "cache" / oid / str(seed) / (key + ".json"),
        dict(key=key, source=directory.name, records=rows),
    )


def test_two_objects_one_policy_and_resume(root, monkeypatch):
    calls = []

    def edit(args, stdout, **kw):
        stdout.write("codex_agent.sh: model gpt-6.3-astra, reasoning effort ultra\n")
        n = X.K.read(X.EDITOR / "history.json")["next_round"]
        assert set(X.K.read(X.EDITOR / "best.json")) == {"1", "2"}
        if n == 3:
            (X.EDITOR / "STOP").write_text("end")
            return
        calls.append(n)
        with (X.EDITOR / "policy.py").open("a") as f:
            f.write(f"\nFAKE_CHANGE={n}\n")
        (X.EDITOR / "notes.txt").write_text("合成记录")

    def work(folder, cpu, gpu):
        for seed in X.DEV:
            for oid in X.IDS:
                execute_fake(folder, oid, seed, local=9 if folder.name == "v1" else 11)

    monkeypatch.setattr(X.subprocess, "run", edit)
    monkeypatch.setattr(G, "evaluate", Mock(side_effect=work))
    X.optimize(2, 2)
    X.optimize(2, 2)
    assert calls == [1, 2] and G.evaluate.call_count == 2
    chosen = X.K.read(root / "selected.json")
    assert chosen["round"] == 2 and chosen["local_held"] == 44 and chosen["held"] == 64
    assert chosen["sha"] == X.K.digest(root / "candidate.py")
    assert not (root / "frozen.py").exists()


def test_missing_batch_is_not_eligible(root):
    execute_fake(root, X.IDS[0], X.DEV[0])
    with pytest.raises(FileNotFoundError):
        X.summarize_object(root, X.IDS[0])
