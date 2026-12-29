import numpy as np
import pytest
from risk_mvp.frontend import slip_a as S


def test_no_future():
    phase = np.array([0] + [1] * 7 + [2])
    has = np.ones((9, 2), bool)
    fn = np.ones_like(has, float)
    ft = fn * 0.4
    x = S.window(phase, has, fn, ft)
    has[6:] = False
    fn[6:] = np.nan
    ft[0] = np.nan
    assert x == S.window(phase, has, fn, ft)
    has[5] = False
    assert S.window(phase, has, fn, ft) is None


def test_archive_and_split():
    rows, x, audit = S.inputs()
    assert x.shape == (565, len(S.FIELDS)) and np.isfinite(x).all()
    assert sum(sum(v.values()) for v in audit.values()) == 1080
    assert sum(v["retry"] for v in audit.values()) == 239
    assert all(r["lead_ticks"] > 0 for r in rows if r["lost"])
    seen = []
    for tr, te in S.folds(rows):
        assert not {rows[i]["object"] for i in tr} & {rows[i]["object"] for i in te}
        assert {rows[i]["lost"] for i in tr} == {0, 1}
        seen.extend(te)
    assert sorted(seen) == list(range(len(rows)))
    assert len(list(S.folds(rows))) == 11


def test_report(tmp_path):
    rows = [
        dict(object="a", mode="fb", lost=y, score=s, alert=int(s >= 0.5), lead_ticks=3)
        for y, s in [(1, 0.8), (0, 0.8), (0, 0.2)]
    ]
    m = S.metrics(rows)
    assert m["auc"] == 0.75 and m["false_rate"] == 0.5 and m["recall"] == 1
    assert S.metrics(rows[:1])["auc"] is None
    S.report(rows, {}, tmp_path)
    assert (tmp_path / "summary.txt").exists()


def test_gpu_guard(monkeypatch):
    monkeypatch.setattr(S.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        S.main()
