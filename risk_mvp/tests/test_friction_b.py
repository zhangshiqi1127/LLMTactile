from unittest.mock import Mock
import pytest

from risk_mvp.frontend import friction_b as B


def test_grade():
    for n in range(1, 6):
        assert B.grade({"roughness": n}) == n
    for n in [0, 6, True, 2.5, "3"]:
        with pytest.raises(ValueError):
            B.grade({"roughness": n})
    with pytest.raises(ValueError):
        B.grade({"roughness": 1, "mu": 0.1})


def test_views_and_resume(tmp_path, monkeypatch, archived_hundred):
    rows, _, _ = B.A.inputs()
    old = B.K.read(B.S.VIEWS / "inputs.json")
    new = B.K.read(B.A.SOURCE / "vlm_inputs.json")
    assert len(set(rows) & set(old["objects"])) == 52
    assert len(set(rows) & set(new["objects"])) == 47
    for o in set(rows) & set(old["objects"]):
        assert B.K.digest(B.S.VIEWS / "photos" / f"{o}.png") == old["photos"][o]
    monkeypatch.setattr(B.D, "OUT", tmp_path)
    (tmp_path / "photos").mkdir()
    egg = B.D.EGG
    image = tmp_path / "photos" / f"{egg}.png"
    image.write_bytes(b"mock")
    with pytest.raises(ValueError, match="三视图"):
        B.views([egg])
    monkeypatch.setattr(B.K, "digest", lambda path: new["photos"][egg])
    monkeypatch.setattr(B.S, "codex_flags", Mock(return_value=set()))
    monkeypatch.setattr(B.S, "preflight", Mock())
    ask = Mock(return_value='{"roughness":2}')
    monkeypatch.setattr(B.S, "ask_json", ask)
    for _ in range(2):
        assert B.ask([egg], tmp_path / "out") == {egg: 2}
    ask.assert_called_once()
    assert "鸡蛋" in ask.call_args.args[3] and "重量" in ask.call_args.args[3]


def test_comparison(tmp_path, monkeypatch, archived_hundred):
    rows, x, groups = B.A.inputs()
    prev = B.baseline(rows)

    def predict(values, train, *, columns):
        assert columns == [*B.A.COLUMNS, "roughness"]
        assert list(train) == groups["train"]
        assert all(values[o] == x[o] + [4] for o in rows)
        return prev, dict.fromkeys(rows, 0.5), {}

    monkeypatch.setattr(B, "OUT", tmp_path)
    monkeypatch.setattr(B.A.P, "require_5090", Mock())
    monkeypatch.setattr(B, "ask", lambda ids, out: dict.fromkeys(ids, 4))
    monkeypatch.setattr(B.A, "predict", predict)
    B.main()
    m = B.K.read(tmp_path / "metrics.json")["测试"]
    assert m["predicted"] == m["friction_A"]
    assert round(m["friction_A"]["mae"], 4) == 0.1778
    rows[B.D.EGG]["split"] = "train"
    with pytest.raises(ValueError, match="划分"):
        B.baseline(rows)
