from unittest.mock import patch

import pytest

from risk_mvp.frontend import hundred_l as L


def test_dual_damage():
    def row(old, clear):
        return dict(first=old, hold_check=dict(held=clear), attempts=[dict(broke=old == "broke")])
    rows = [row("broke", True), row("held", False), row("no_lift", True), row("held", True)]
    assert L.counts(rows) == (4, 2, 2, 1)


@pytest.mark.parametrize("k,expected", [(21, "hundred_K"), (20, "hundred_E"), (19, "hundred_E")])
def test_train_only_selection(k, expected, tmp_path, monkeypatch):
    root = tmp_path / "hundred_K"
    parent = tmp_path / "hundred_E"
    parent.mkdir()
    (parent / "frozen.py").write_text("E")
    L.J.save(root / "reference.json", {"o": dict(held=20, counts={"held": 20, "lost": 28})})
    (root / "frozen.py").write_text("K")
    L.J.save(root / "pose.json", dict(round=1, dev_held=[k, 0], delta=k-20,
                                       sha256=L.K.digest(root / "frozen.py")))
    L.J.save(root / "rounds/v1/feedback.json", dict(held=k, objects={
        "o": dict(held=k, counts={"held": k, "lost": 48-k})}))
    monkeypatch.setattr(L.jobs, "ROOT", root)
    monkeypatch.setattr(L.jobs.archive, "PARENT", parent)
    monkeypatch.setattr(L.jobs.archive, "PARENT_SHA", L.K.digest(parent / "frozen.py"))
    with patch.object(L.data, "split", return_value=dict(train=["o"])):
        assert L.select()[0].parent.name == expected


def test_config():
    with L.current(), L.base.current():
        split = L.A.D.split()
        assert [len(split[s]) for s in ("train", "test")] == [59, 39]
        assert len(L.A.D.catalog()) == 98
        assert L.J.ROOT == L.A.ROOT == L.ROOT
        assert L.J.SEEDS["train"] not in (*L.base.DEV, 7001, 7002, L.COLLECT)
        assert L.J.HOLDS["eval"] == "moduleB_fb_q"
        assert L.A.R.FACTOR == .9
        assert L.N * len(split["train"]) * len(L.K.LEVELS) == 11328


def test_each_grip_preserves_observer():
    class Scene:
        def step(self, target, ticks=1):
            pass

        def ik(self):
            pass

    sc = Scene()
    seen = []
    with patch.object(sc, "step", lambda target, ticks=1: seen.append(target)), L.keep_observer():
        for i in range(3):
            with L.A.FB.staged_lift(sc, L.SimpleNamespace(phase="hold")):
                sc.step(i)
            sc.step(i)
    assert seen == [0, 0, 1, 1, 2, 2]
    assert "step" not in vars(sc)
