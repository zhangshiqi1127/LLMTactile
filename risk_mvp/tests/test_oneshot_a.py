"""只检查单次调用、缓存、配对及统计。模型及物理执行均不调用。"""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from risk_mvp.frontend import oneshot_a as A, oneshot_inputs as I, oneshot_pose as P

ANS = dict(two_thumb=6.2, two_opposing=6.0, three_thumb=4.2, three_index=2.0, three_middle=2.1)


@pytest.fixture
def root(tmp_path, monkeypatch):
    for module in (A, I):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(I, "BOX", tmp_path / "box")
    monkeypatch.setattr(I, "POLICY", I.BOX / "policy.py")
    monkeypatch.setattr(A.L, "ROOT", tmp_path / "original")
    (tmp_path / "private").mkdir()
    return tmp_path


def test_once_and_anonymous_interface(root, monkeypatch):
    src = """from risk_mvp.frontend import api, hundred_k_geometry
def plan(obs):
    assert set(obs)=={'points', 'center', 'height', 'attempt'}
    return api.validate(api.library_pose(obs, 'pinch'))[0]
"""

    def fake(cmd, **kwargs):
        assert cmd == ["bash", str(I.LAUNCH), "generate"]
        I.J.save(root / "editor/reply.json", dict(source=src))

    gen = Mock(side_effect=fake)
    with monkeypatch.context() as m:
        m.setattr(I.subprocess, "run", gen)
        assert I.generate() == I.generate()
        gen.assert_called_once()
    assert (I.BOX / "ur7e_xhand_sim/sources/xhand").is_dir()
    assert not (I.BOX / "risk_mvp/grasp/__init__.py").exists()
    sample = dict(
        center=[-0.5, -0.13, 0.23], height=0.06, attempt=0, points=[[-0.01, 0, -0.03], [0.01, 0, 0.03]]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "oneshot_pose.py"],
        input=json.dumps([sample]),
        cwd=I.BOX,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(proc.stdout)[0]
    assert result["plan"]["press"] == ["thumb", "index"]
    assert "forces" not in result["plan"]
    I.POLICY.write_text("def plan(x): return None")
    with pytest.raises(ValueError, match="抓姿代码"):
        I.generate()


def test_unusable_source_never_regenerated(root, monkeypatch):
    I.J.save(root / "editor/reply.json", dict(source="x = 1"))
    agent = Mock()
    monkeypatch.setattr(I.subprocess, "run", agent)
    with pytest.raises(ValueError, match="plan"):
        I.generate()
    agent.assert_not_called()


def test_force_only_once(root, monkeypatch):
    answer = Mock(return_value=json.dumps(ANS))
    monkeypatch.setattr(I.V.S, "ask_json", answer)
    for _ in range(2):
        assert I.force("obj1", dict(name="水杯", grams=70), Path("views.png"), set()) == ANS
    answer.assert_called_once()
    prompt = answer.call_args.args[3]
    assert "水杯" in prompt and "70 克" in prompt and "obj1" not in prompt
    assert I.targets(["thumb", "index"], ANS) == dict(thumb=6.2, index=6.0)
    assert I.targets(["thumb", "middle"], ANS) == dict(thumb=6.2, middle=6.0)
    assert I.targets(["thumb", "index", "middle"], ANS) == dict(thumb=4.2, index=2.0, middle=2.1)
    for bad in [0, -1, True, 25.1, float("nan")]:
        with pytest.raises(ValueError):
            I.validate_force(dict(ANS, two_thumb=bad))


def test_policy_rejection_keeps_slot():
    def fault(x):
        raise RuntimeError("dummy")

    for func in (fault, lambda x: None, lambda x: dict(finger_set="wrong")):
        out = P.predict(func, [{"attempt": 0}] * 3)
        assert len(out) == 3 and all(r["plan"] is None for r in out)


def test_paired_no_retry_and_damage_precedence(root, monkeypatch):
    oid, seed = A.cases()[0]
    I.BOX.mkdir()
    I.POLICY.write_text("frozen")
    monkeypatch.setattr(A.L, "N", 3)
    I.J.save(A.L.plan_path(oid, seed), dict(observed="same"))
    I.J.save(root / "forces" / f"{oid}.json", ANS)
    p = dict(plan=dict(press=["thumb", "index"]))
    I.J.save(root / "plans" / f"{oid}.json", dict(observed="same", rows=[p, p, dict(plan=None)]))
    digest, plans = A.inputs(oid, seed)
    rows = [
        dict(
            object=oid,
            layout=i,
            yaw_deg=i * 8,
            mass_factor=0.9,
            mu=0.4,
            first="lost_hold",
            mean_hold_N=1.5,
            attempts=[dict(threshold_N=5.0, forces_used=plans[0]["forces"], broke=False)],
            hold_check=dict(held=True, frames=120, hz=60),
        )
        for i in range(3)
    ]
    I.J.save(A.reference(oid), dict(seed=seed, records=rows))
    rows[1]["first"] = "broke"
    rows[1]["attempts"][0]["broke"] = True
    rows[2].update(first="invalid_plan", hold_check=None, attempts=[], mean_hold_N=None)
    sim = Mock(return_value=rows)
    monkeypatch.setattr(A.E, "simulate", sim)
    A.execute(oid, seed)
    sim.assert_called_once_with(oid, seed, A.part(oid), digest, plans)
    new, old = A.paired(oid, seed)
    m = A.metrics(new)
    assert (m["n"], m["held"], m["damage"], m["invalid"], m["fail"], m["force"]) == (3, 1, 1, 1, 1, 1.5)
    assert A.metrics(old)["held"] == 3
    old[0]["attempts"][0]["threshold_N"] += 0.1
    I.J.save(A.reference(oid), dict(seed=seed, records=old))
    with pytest.raises(ValueError, match="判损"):
        A.paired(oid, seed)


def test_full_scope():
    cases = A.cases()
    assert len({o for o, _ in cases}) == len(cases) == 98
    assert A.L.N == 24
    assert [s for _, s in cases] == [8002] * 39 + [7003] * 59
    assert not any("webcam" in o or o == "ds_ext_008_plastic_bowl" for o, _ in cases)
    assert A.L.base.NEW in dict(cases)


def test_report_all_denominators(root, monkeypatch):
    I.BOX.mkdir()
    I.POLICY.write_text("frozen")
    I.J.save(root / "frozen.json", {"sha256": I.K.digest(I.POLICY)})
    # 以下仅为汇总测试的合成数据。故意使两组成功率不同，区分等权和按回合加权。
    yes = dict(first="lost_lift", hold_check=dict(held=True), mean_hold_N=1.0)
    failed = dict(first="broke", hold_check=dict(held=True), mean_hold_N=2.0)
    raw = [yes] * 24
    monkeypatch.setattr(A, "paired", lambda o, seed: (raw if seed == 8002 else [failed] * 24, raw))
    A.report()
    m = A.K.read(root / "metrics.json")
    assert m["groups"]["测试"][0]["n"] == 936
    assert m["groups"]["训练新摆放"][0]["n"] == 1416
    assert m["groups"]["测试中未参与早期训练"][0]["n"] == 672
    assert m["groups"]["全部"][0]["n"] == 2352
    assert m["groups"]["全部"][0]["rate"] == pytest.approx(100 * 39 / 98)
    assert "等权平均 50.00%" in (root / "summary.md").read_text()


def test_resume_complete_never_calls_models(root, monkeypatch):
    mock = Mock()
    monkeypatch.setattr(A, "prepare", lambda: ({}, {}))
    monkeypatch.setattr(A, "paired", lambda oid, seed: None)
    monkeypatch.setattr(A, "report", mock)
    monkeypatch.setattr(A.L.A.P, "require_5090", lambda: "mock")
    never = Mock(side_effect=AssertionError)
    for name in ("force", "generate", "plan"):
        monkeypatch.setattr(I, name, never)
    monkeypatch.setattr(A.E, "simulate", never)
    for oid, seed in A.cases():
        A.J.save(A.part(oid) / "results.json", {})
    A.run()
    mock.assert_called_once()
    never.assert_not_called()
