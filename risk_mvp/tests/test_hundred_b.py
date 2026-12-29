"""离线核查原归档、方块复用、设备限制及控制器参数；不训练、不启动仿真。"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from risk_mvp.frontend import hundred_b as B

D, A, K = B.D, B.A, B.K


def test_groups_and_baseline(archived_hundred):
    groups = B.groups()
    assert len(groups["test"]) == 29 and len(groups["train"]) == 70
    assert set(groups["test"]) == set(D.split()["test"]) - {B.EXCLUDED}
    assert set(B.COOKIES) | {D.EGG} <= set(groups["test"])
    rows = [
        r
        for s in groups
        for r in K.read(B.SOURCE / "eval" / f"full_{s}" / "results.json")["records"]
        if r["object"] in groups[s]
    ]
    assert len(rows) == 2376 and all(r["n_attempts"] == 1 for r in rows)
    assert K.stats(rows)["held"] == 1175


def test_reuse_same_support(monkeypatch):
    items = D.catalog()
    monkeypatch.setattr(D.D, "install", lambda: None)
    monkeypatch.setattr(D.objects, "CATALOG", {})
    monkeypatch.setattr(D.objects, "CATEGORIES", {})
    with patch.dict(D.phone15.SUPPORTS, B.SUPPORTS):
        D.install(items)
    for o in B.COOKIES:
        assert D.objects.CATALOG[o]["stand"] == D.objects.CATALOG["ph_crisps"]["stand"]
        assert D.objects.CATALOG[o]["stand"]["lift"] == 0.05
        assert o not in D.phone15.SUPPORTS


def test_batch_mu(monkeypatch, tmp_path):
    items = D.catalog()
    old = (B.N.MU_NOM, A.FB.MU_HAT)

    def check(o, policy, lays, runner, seed, log):
        mu = items[o]["mu"]
        assert B.N.MU_NOM == mu == A.FB.MU_HAT
        assert B.N.need_N(1.0, 0.1) == pytest.approx(0.981 / mu)
        return []

    wrapper = B.evaluate_with_mu(check, items, tmp_path)
    for o in [D.EGG, *B.COOKIES, "ph_bulb"]:
        wrapper(o, None, [{"mu": items[o]["mu"]}], SimpleNamespace(traces={}), 0)
        assert old == (B.N.MU_NOM, A.FB.MU_HAT)
    with pytest.raises(ValueError, match="摩擦"):
        wrapper(D.EGG, None, [{"mu": 0.8}], None, 0)


def test_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "OUT", tmp_path)
    monkeypatch.setattr(A.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="5090"):
        B.run()
    with pytest.raises(SystemExit, match="5090"):
        B.worker("test")
    assert not list(tmp_path.iterdir())


def test_schedule(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "OUT", tmp_path)
    monkeypatch.setattr(B, "prepare", lambda: None)
    monkeypatch.setattr(B, "report", lambda: None)
    jobs = []

    def fake(cmd, env, **kw):
        split = cmd[-1]
        assert ("FRONTEND_HOLDOUT" in env) == (split == "test")
        jobs.append(split)
        (tmp_path / "eval" / f"full_{split}" / "results.json").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(B.subprocess, "run", fake)
    B.run()
    B.run()
    assert jobs == ["test", "train"]
