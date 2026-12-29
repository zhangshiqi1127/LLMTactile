from collections import Counter
import pytest
from risk_mvp.frontend import floor_b as F


def test_source(monkeypatch, tmp_path, archived_hundred):
    raw = F.load_grades()
    assert Counter(raw.values()) == {1: 33, 2: 40, 3: 15, 4: 11}
    assert F.B.EXCLUDED not in raw
    monkeypatch.setattr(F, "SOURCE", tmp_path / "roughness.json")
    F.A.K.save(F.SOURCE, dict(raw, extra=1))
    with pytest.raises(ValueError):
        F.load_grades()
    raw[next(iter(raw))] = True
    F.A.K.save(F.SOURCE, raw)
    with pytest.raises(ValueError):
        F.load_grades()


def test_object_weights():
    r = dict(object="a", mass=0.1, n=2, target_N=1)
    data = F.samples([r, r, dict(r, object="b"), dict(r, target_N=None)], {"a": 1, "b": 2}, {2: 4})
    assert [v[2] for v in data] == [0.5, 0.5, 1]


def test_leave_out_and_report(monkeypatch, tmp_path, archived_hundred):
    monkeypatch.setattr(F, "OUT", tmp_path / "out")
    monkeypatch.setattr(F.A.P, "require_5090", lambda: "mock")
    seen = []
    original = F.fit

    def audit(rows, g):
        seen.append({r["object"] for r in rows})
        return original(rows, g)

    monkeypatch.setattr(F, "fit", audit)
    monkeypatch.setattr(F, "solve", lambda data: dict.fromkeys({d[0] for d in data}, 1.0))
    F.main()
    train = set(F.A.D.split()["train"])
    assert seen == [train - {o} for o in sorted(train)] + [train]
    m = F.A.K.read(F.OUT / "metrics.json")["overall"]
    assert m["branch"] == m["fixed"]
    assert (m["fixed"]["held"], m["fixed"]["broke"]) == (751, 116)
    model = F.A.K.read(F.OUT / "calibration.json")
    assert set(model["objects"]) == set(F.load_grades())
    assert model["labeled_counts"] == {"1": 16, "2": 20, "3": 10, "4": 8}
    assert model["by_grade"]["5"]["alpha"] is None
    assert sum(v["labels"] for v in model["by_grade"].values()) == 677
    assert "5" not in model["alpha"]


def test_order_on_gpu():
    if not F.torch.cuda.is_available():
        pytest.skip("仅在 RTX 5090 检验 CUDA 求解")
    F.A.P.require_5090()
    alpha = F.solve([(1, 0.3, 1), (2, 0.8, 1), (3, -0.1, 1), (4, -0.4, 1)])
    assert 2 >= alpha[1] >= alpha[2] > 1 > alpha[3] >= alpha[4] >= 0.5
    assert 5 not in alpha
    assert F.solve([(1, 0.0, 1), (3, 0.0, 1)]) == {1: 1.0, 3: 1.0}
