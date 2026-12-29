from unittest.mock import patch

import pytest

from risk_mvp.frontend import friction_a as F


def test_sources(archived_hundred):
    rows, x, groups = F.inputs()
    assert len(rows) == len(x) == 99 and F.B.EXCLUDED not in rows
    assert all(len(v) == len(F.COLUMNS) for v in x.values())
    assert [len(groups[k]) for k in ("train", "test")] == [36, 16]
    assert not set(groups["train"]) & set(groups["test"])
    assert sum(rows[o]["quality"] == "repeat" for o in groups["test"]) == 12
    assert F.D.EGG in groups["test"] and rows[F.D.EGG]["quality"] == "weak"
    assert {r["name"] for r in rows.values() if r["quality"] == "未确认当前状态"} == {"透明水瓶·空瓶", "肥皂盒·有皂"}
    assert all(
        r["measured"] is None
        for r in rows.values()
        if r["kind"] in ("index_shared", "surface_analogy", "previous_specimen")
    )


def test_visual_inputs_only():
    a = {"材质": "金属", **dict.fromkeys(F.S.FLAGS, "未知")}
    g = dict(mass_kg=0.2, extent_m=[0.2, 0.1, 0.3])
    grade = dict(grade=3, confidence=0.9)
    assert F.features(a, grade, g) == F.features(
        a, grade, dict(g, mu=1, damage_N=2, extent_m=[0.3, 0.1, 0.2])
    )


def test_folds():
    def fake(x, labels, targets, *, columns):
        assert columns == F.COLUMNS
        assert set(labels).isdisjoint(targets)
        assert set(labels) <= {"a", "b", "c"}
        return dict.fromkeys(targets, 1.0), {}

    with patch.object(F.P, "require_5090", return_value="mock"), patch.object(
        F, "fit_predict", side_effect=fake
    ):
        pred, ref, model = F.predict(dict.fromkeys("abcd"), dict(a=1, b=2, c=3))
    assert set(pred) == set("abcd") and model["train"] == list("abc")
    assert ref == dict(a=2.5, b=2, c=1.5, d=2)


def test_metrics():
    m = F.metrics([dict(measured=0.2, p=0.4), dict(measured=0.6, p=0.3)], "p")
    assert m == pytest.approx(dict(n=2, mae=0.25, factor=2, over_1_5x=1))


def test_no_cpu():
    with patch.object(F.torch.cuda, "is_available", return_value=False), pytest.raises(SystemExit):
        F.main()


def test_report(tmp_path, monkeypatch, archived_hundred):
    rows, _, _ = F.inputs()
    dummy = dict.fromkeys(rows, 0.5)
    monkeypatch.setattr(F, "OUT", tmp_path)
    monkeypatch.setattr(F.P, "require_5090", lambda: "mock")
    monkeypatch.setattr(F, "predict", lambda x, train: (dummy, dummy, {}))
    F.main()
    scores = F.K.read(tmp_path / "metrics.json")
    assert scores["测试"]["predicted"]["n"] == 16
    assert scores["训练逐件留一"]["predicted"]["n"] == 36
    assert "鸡蛋 weak" in (tmp_path / "summary.txt").read_text()
    with (tmp_path / "predictions.csv").open(encoding="utf-8-sig") as f:
        data = list(F.csv.DictReader(f))
    assert len(data) == 99 and sum(not r["measured"] for r in data) == 47
