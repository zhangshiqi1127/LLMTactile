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


def test_both_cookie_supports(monkeypatch):
    @contextmanager
    def check(root, items):
        for oid in items:
            assert D.D.phone15.SUPPORTS[oid] == D.D.phone15.SUPPORTS["ph_crisps"] == 0.05
        yield

    monkeypatch.setattr(D.D, "scene_assets", check)
    with D.scene_assets(None, D.B.COOKIES):
        pass
    assert not set(D.B.COOKIES).intersection(D.D.phone15.SUPPORTS)
