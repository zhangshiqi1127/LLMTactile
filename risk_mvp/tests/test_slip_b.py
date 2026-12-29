import numpy as np
from risk_mvp.frontend import slip_b as B


def test_causal():
    phase = np.array([0] + [1] * 6 + [2] * 3 + [-1])
    has = np.ones((11, 2), bool)
    has[8] = False
    fn = np.ones_like(has, float)
    ft = fn * 0.5
    x = B.windows(phase, has, fn, ft)
    assert len(x) == 3
    ft[6:] = 3
    np.testing.assert_array_equal(x[0], B.windows(phase, has, fn, ft)[0])
    fn[8:] = np.nan
    assert np.isfinite(B.windows(phase, has, fn, ft)).all()


def test_labels():
    y = B.labels(dict(lost=1, lead_ticks=13), 13)
    assert y.tolist() == [0] * 3 + [1] * 10
    assert not B.labels(dict(lost=0, lead_ticks=8), 8).any()


def test_first_only(tmp_path):
    def run(lost, s):
        return B.decision(dict(lost=lost, mode="fb", object="a"), np.array(s))

    hit = run(1, [1] * 11)
    assert hit["warning_lead"] == 10 and hit["alarm_frame"] == 6
    early = run(1, [1, 1, 0] + [1] * 9)
    assert early["result"] == "early"
    rows = [hit, early, run(0, [1, 1, 1]), run(0, [0, 1, 0]), run(1, [0, 1])]
    m = B.metrics(rows)
    assert m["precision"] == m["recall"] == 1 / 3 and m["false_rate"] == 0.5
    B.report(rows, {}, tmp_path)
    assert (tmp_path / "summary.txt").exists()


def test_pairing():
    rows, x, y, owner, _ = B.inputs()
    assert x.shape == (102576, 12) and y.sum() == 1114
    assert np.array_equal(np.unique(owner), np.arange(565))
    for train, test in B.A.folds(rows):
        assert not {rows[i]["object"] for i in train} & {rows[i]["object"] for i in test}
        assert set(y[np.isin(owner, train)]) == {0, 1}
