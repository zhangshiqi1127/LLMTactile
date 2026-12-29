from contextlib import contextmanager

from risk_mvp.frontend import dataset99 as D


def test_only_small_cookie_moved():
    old = D.B.groups()
    new = D.split()
    assert set(new["train"]) == set(old["train"]) | {"h_small_cookie"}
    assert set(new["test"]) == set(old["test"]) - {"h_small_cookie"}
    assert not set(new["train"]).intersection(new["test"])
    assert "h_big_cookie" in new["test"]
    assert D.B.EXCLUDED not in new["train"] + new["test"]
    assert len(old["test"]) == 29 and "h_small_cookie" in old["test"]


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
