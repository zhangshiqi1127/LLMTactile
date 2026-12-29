import sys
import pytest
from risk_mvp.frontend import floor_b as F


def test_direction_and_ids():
    items = F.A.D.catalog()
    raw = {v["dataset_id"]: {"level": 1} for v in items.values()}
    assert len(raw) == 100
    assert set(F.normalize(raw, items, "higher-slip", "level").values()) == {5}
    assert set(F.normalize(raw, items, "higher-grip", "level").values()) == {1}
    with pytest.raises(ValueError):
        F.normalize(dict.fromkeys(items, True), items, "higher-slip")
    raw.popitem()
    with pytest.raises(ValueError):
        F.normalize(raw, items, "higher-slip", "level")


def test_object_weights():
    r = dict(object="a", mass=0.1, n=2, target_N=1)
    data = F.samples([r, r, dict(r, object="b"), dict(r, target_N=None)], {"a": 1, "b": 2}, {2: 4})
    assert [v[2] for v in data] == [0.5, 0.5, 1]


def test_leave_out_and_report(monkeypatch, tmp_path):
    grades = dict.fromkeys(F.A.D.catalog(), 3)
    path = tmp_path / "source.json"
    F.A.K.save(path, grades)
    monkeypatch.setattr(sys, "argv", ["floor_b", "--grades", str(path), "--direction", "higher-slip"])
    monkeypatch.setattr(F, "OUT", tmp_path / "out")
    monkeypatch.setattr(F.A.P, "require_5090", lambda: "mock")
    seen = []
    original = F.fit

    def audit(rows, g):
        seen.append({r["object"] for r in rows})
        return original(rows, g)

    monkeypatch.setattr(F, "fit", audit)
    monkeypatch.setattr(F, "solve", lambda data: dict.fromkeys(F.GRADES, 1.0))
    F.main()
    train = set(F.A.D.split()["train"])
    assert seen == [train - {o} for o in sorted(train)] + [train]
    m = F.A.K.read(F.OUT / "metrics.json")["overall"]
    assert m["branch"] == m["fixed"]
    assert (m["fixed"]["held"], m["fixed"]["broke"]) == (751, 116)
    model = F.A.K.read(F.OUT / "calibration.json")
    assert sum(v["excluded"] for v in model["objects"].values()) == 1
    assert model["labeled_counts"] == {"3": 54}


def test_order_on_gpu():
    if not F.torch.cuda.is_available():
        pytest.skip("仅在 RTX 5090 检验 CUDA 求解")
    F.A.P.require_5090()
    alpha = F.solve([(1, 0.3, 1), (2, 0.8, 1), (4, -0.8, 1), (5, -0.3, 1)])
    assert 2 >= alpha[1] >= alpha[2] > alpha[3] == 1 > alpha[4] >= alpha[5] >= 0.5
