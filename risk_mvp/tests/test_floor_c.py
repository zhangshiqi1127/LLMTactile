from copy import deepcopy

import pytest

from risk_mvp.frontend import floor_c as F


def test_subset_and_multiplier(archived_hundred):
    p = F.protocol()
    assert set(p["ids"]) == set(F.B.groups()["test"]) & {o for o, g in F.F.load_grades().items() if g == 1}
    assert len(p["ids"]) == 12
    for n in ("2", "3"):
        base = F.N.need_N(p["fixed"][n], 0.1)
        adjusted = F.N.need_N(p["adjusted"][n], 0.1)
        assert adjusted / base == pytest.approx(1.109569472067845)


@pytest.fixture
def records(archived_hundred):
    p = F.protocol()
    data = F.K.read(F.SOURCE / "eval/full_test/results.json")
    return [r for r in data["records"] if r["object"] in p["ids"]]


def test_pairs(records):
    assert len(records) == 288
    alt = deepcopy(records)
    alt[0]["attempts"][0]["plan"]["offset"][0] += 0.01
    with pytest.raises(ValueError, match="不能配对"):
        F.pairs(records, alt)
    alt = deepcopy(records)
    alt[0]["attempts"][0]["force_module"]["q_hi_N"] += 1
    with pytest.raises(ValueError, match="上限"):
        F.pairs(records, alt)


def test_case_accounting(records):
    alt = deepcopy(records)
    next(r for r in alt if r["first"] == "held")["first"] = "broke"
    next(r for r in alt if r["first"] == "lost_lift")["first"] = "held"
    stats = F.stats(F.pairs(records, alt))
    assert stats["saved"] == stats["regressed"] == stats["new_damage"] == 1
    assert stats["fixed"]["held"] == stats["adjusted"]["held"]


def test_read_full_and_reject_wrong_k(tmp_path, monkeypatch, records):
    p = F.protocol()
    monkeypatch.setattr(F, "OUT", tmp_path)
    data = F.K.read(F.SOURCE / "eval/full_test/results.json")
    data["records"] = records
    data["astra_props"] = {o: data["astra_props"][o] for o in p["ids"]}
    for arm in F.ARMS:
        folder = tmp_path / arm
        folder.mkdir()
        F.K.save(folder / "results.json", data)
        F.K.save(folder / "picks.json", [{}] * len(records))
    assert F.read_arm("fixed", p) == records
    with pytest.raises(ValueError, match="施力异常"):
        F.read_arm("adjusted", p)
