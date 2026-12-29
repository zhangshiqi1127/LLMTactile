from contextlib import contextmanager

import pytest

from risk_mvp.frontend import dataset99 as D


def test_rebalanced_split():
    old = D.B.groups()
    new = D.split()
    catalog = D.D.catalog()
    moved = set(new["test"]) - set(old["test"])
    assert {catalog[o]["name"] for o in moved} == {
        "桃子", "柿子", "肉桂卷", "纸杯蛋糕", "薄塑料杯", "空冰淇淋脆筒",
        "饼干纸盒", "金枪鱼罐头", "喷雾瓶", "软捏捏玩具", "马克杯",
    }
    assert len(new["train"]) == 60 and len(new["test"]) == 39
    assert set(new["train"]) == (set(old["train"]) - moved) | {"h_small_cookie"}
    assert set(old["test"]) - set(new["test"]) == {"h_small_cookie"}
    assert set(new["train"]).isdisjoint(new["test"])
    assert "h_big_cookie" in new["test"] and "ph_mug" in new["train"]
    assert D.B.EXCLUDED not in new["train"] + new["test"]
    assert len(old["test"]) == 29 and "h_small_cookie" in old["test"]
    prior_train = D.K.read(D.B.SOURCE / "train_ids.json")
    assert set(D.K.read(D.SPLIT)["test_seen_in_hundred_a_train"]) == moved == set(prior_train) & set(new["test"])


@pytest.mark.parametrize("item", ["h_clear_water_bottle_half", "h_soapbox_empty"])
def test_no_shared_shell_across_groups(item, monkeypatch, tmp_path):
    data = D.K.read(D.SPLIT)
    index = data["test"].index(item)
    data["test"][index], data["train"][0] = data["train"][0], item
    monkeypatch.setattr(D, "SPLIT", tmp_path / "split.json")
    D.K.save(D.SPLIT, data)
    with pytest.raises(ValueError, match="同一外壳"):
        D.split()


def test_shared_cube_placement(monkeypatch):
    raised = {"ph_crisps", "h_big_cookie", "h_small_cookie", "ds_new_14", "ds_bread_sesame_ring"}
    assert {"ds_new_14", "ds_bread_sesame_ring"} <= set(D.split()["train"])
    original = D.D.phone15.SUPPORTS.copy()
    monkeypatch.setattr(D.D.D, "install", lambda: None)
    monkeypatch.setattr(D.D.objects, "CATALOG", {})
    monkeypatch.setattr(D.D.objects, "CATEGORIES", {})

    @contextmanager
    def check(root, items):
        D.D.install(items)
        stands = {o: v["stand"] for o, v in D.D.objects.CATALOG.items() if "stand" in v}
        assert set(stands) == raised
        assert all(s == dict(box=True, lift=0.05, posts=[(0., 0., 0.05, 0.025)]) for s in stands.values())
        yield

    monkeypatch.setattr(D.D, "scene_assets", check)
    catalog = D.D.catalog()
    with D.scene_assets(None, {o: catalog[o] for o in D.split()["train"] + D.split()["test"]}):
        pass
    assert D.D.phone15.SUPPORTS == original
    assert set(D.B.SUPPORTS) == set(D.B.COOKIES)
