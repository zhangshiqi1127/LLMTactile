"""仅检查已有轨迹、场景接线、统计和调度，不运行仿真。"""
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from risk_mvp.frontend import hundred_c as H


def test_actual_reuse_and_partition():
    p = H.protocol()
    assert len(p["ids"]) == 29 and len(H.REUSE) == 4
    assert set(p["ids"]) == set(H.D.split()["test"]) - {"h_ss_webcam"}
    assert [H.K.stats(H.read_object(o, p))["held"] for o in H.REUSE] == [24, 24, 24, 11]
    todo = [o for o in p["ids"] if o not in H.REUSE]
    batches = H.batches(todo, 4)
    assert len(batches) == 4 and sorted(sum(batches, [])) == sorted(todo)
    assert {b[0] for b in batches} >= set(H.B.COOKIES)
    assert len(todo) == 25 and len(set(todo)) == 25


def test_no_repeat_and_no_train(monkeypatch):
    p = H.protocol()
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    for o in [H.D.EGG, "h_ss_webcam", "ph_bulb"]:
        with pytest.raises(SystemExit):
            H.worker([o], p)


def test_new_cookie_route(tmp_path, monkeypatch):
    p = H.protocol()
    monkeypatch.setattr(H, "OUT", tmp_path)
    monkeypatch.setenv("FRONTEND_HOLDOUT", "1")
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace(__version__=p["engine"]))
    shutil.copyfile(H.F.POLICY, tmp_path / "frozen.py")
    monkeypatch.setattr(H.K, "read", lambda path: [])
    monkeypatch.setattr(H.T, "check_scene", Mock())
    monkeypatch.setattr(H.T.C.A.H, "evaluate_object", Mock())
    mockrow = dict(first="held", attempts=[{}])
    monkeypatch.setattr(H, "read_object", lambda *a: [mockrow] * 24)
    monkeypatch.setattr(H.D.phone15, "cmd_signals", lambda a: (a.run / "signals.npz").touch())
    monkeypatch.setattr(H.D.D, "install", lambda: None)
    monkeypatch.setattr(H.D.objects, "CATALOG", {})
    monkeypatch.setattr(H.D.objects, "CATEGORIES", {})
    calls = []

    def simulate(items, split, seed, k, policy, out, **kw):
        o = next(iter(items))
        assert split == "test" and seed == 8001 and k == p["k"]
        assert kw == dict(trace=True, angular=False, match_hand_to_object=False)
        H.D.install(items)
        info = H.D.objects.CATALOG[o]
        assert info["stand"] == dict(box=True, lift=0.05, posts=[(0.0, 0.0, 0.05, 0.025)])
        H.T.C.A.H.evaluate_object(
            o, None, [], SimpleNamespace(sc=SimpleNamespace(info=info, stand=[1])), seed
        )
        calls.append(o)
        (out / "results.json").touch()

    monkeypatch.setattr(H.F, "run_full", simulate)
    for _ in range(2):
        H.worker(H.B.COOKIES, p)
    assert calls == list(H.B.COOKIES)
    assert not set(H.B.COOKIES).intersection(H.D.phone15.SUPPORTS)


def test_resume(tmp_path, monkeypatch):
    from risk_mvp import scene

    p = H.protocol()
    monkeypatch.setattr(H, "OUT", tmp_path)
    done = tmp_path / H.B.COOKIES[0]
    done.mkdir()
    (done / "done.txt").touch()
    monkeypatch.setattr(H, "read_object", Mock())
    monkeypatch.setattr(H.D, "mesh_path", lambda *a: H.F.POLICY)
    p["meshes"] = dict.fromkeys(p["ids"], p["policy"])
    monkeypatch.setattr(scene, "build", Mock())
    monkeypatch.setattr(scene, "build_platform", Mock())
    proc = Mock(return_value=SimpleNamespace(wait=lambda: 0))
    monkeypatch.setattr(H.subprocess, "Popen", proc)
    monkeypatch.setattr(H, "report", Mock())
    H.run(p, 4)
    work = [o for call in proc.call_args_list for o in call.args[0][5:]]
    assert len(work) == 24 and set(work) == set(p["ids"]) - set(H.REUSE) - {done.name}


def test_summary(tmp_path, monkeypatch):
    p = H.protocol()
    monkeypatch.setattr(H, "OUT", tmp_path)
    original = H.read_object

    def sample(o, protocol):
        if o in H.REUSE:
            return original(o, protocol)
        return [dict(first="never_touched", attempts=[{}])] * 24

    monkeypatch.setattr(H, "read_object", sample)
    H.report(p)
    m = H.K.read(tmp_path / "metrics.json")
    assert m["test"]["held"] == 83 and m["test"]["n"] == 696
    assert len(m["objects"]) == 29
    assert "大饼干" in (tmp_path / "summary.md").read_text()
