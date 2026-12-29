import numpy as np
import pytest
from risk_mvp.frontend import force_floor as F


def test_boundaries():
    assert F.target(["lost_lift", "held", "lost_hold"]) == (0.5, "bracket")
    assert F.target(["held", "held"]) == (None, "lowest_held")
    assert F.target(["lost_lift", "broke"]) == (None, "never_held")
    for before in (["table"], ["lost_close"], ["never_touched"], ["broke", "lost_hold"]):
        assert F.target(before + ["held"]) == (None, "ambiguous")


def test_inputs_and_reference():
    rows, x = F.inputs()
    assert x.shape == (1680, len(F.COLUMNS)) and np.isfinite(x).all()
    assert len({r["object"] for r in rows if r["target_N"]}) == 54
    assert sum(r["target_N"] is not None for r in rows) == 677
    assert {r["object"] for r in rows}.isdisjoint(F.D.split()["test"])
    ratios, fingers = F.reference(rows)
    assert [round(F.N.factor(ratios, fingers, F.Q, n), 4) for n in (2, 3)] == [4.9424, 3.2125]
    oid = next(o for o in ratios if ratios[o])
    prev = F.N.factor(ratios, fingers, F.Q, fingers[oid], leave=oid)
    ratios[oid] = [999]
    assert prev == F.N.factor(ratios, fingers, F.Q, fingers[oid], leave=oid)


def test_predict_and_lookup():
    model = dict(weights=[0], bias=1, margin=0)
    assert F.predict_floor(model, [3], 0.1) == pytest.approx(1.962)
    r = dict(outcomes=["lost_lift"] * 4 + ["held"] * 2 + ["broke"] * 2, target_N=4)
    assert F.evaluate(r, 4) == dict(need_N=4, level_N=4, outcome="held", error_steps=0)
    assert F.evaluate(r, 32)["level_N"] == 16


def test_folds_and_report(monkeypatch, tmp_path):
    rows, x = F.inputs()

    # 用常数替身检查留出和输出，不在本机拟合。
    def stub(values, part):
        assert len({r["object"] for r in part}) == 69
        assert len(part) == len(values) == 69 * 24
        return dict(weights=[0] * values.shape[1], bias=0, margin=0)

    monkeypatch.setattr(F.P, "require_5090", lambda: "mock")
    monkeypatch.setattr(F, "train_branch", stub)
    monkeypatch.setattr(F, "inputs", lambda: (rows, x))
    monkeypatch.setattr(F, "OUT", tmp_path)
    F.main()
    report = F.K.read(tmp_path / "metrics.json")
    assert len(report["objects"]) == 70
    assert report["overall"]["branch"]["n"] == 1680
    assert sum(1 for _ in (tmp_path / "predictions.csv").open()) == 1681


def test_guard(monkeypatch):
    monkeypatch.setattr(F.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        F.main()
