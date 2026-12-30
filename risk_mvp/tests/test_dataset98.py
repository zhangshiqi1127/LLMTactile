"""仅核对名单、历史记录和场景入口，不加载仿真。"""
import numpy as np
import pytest

from risk_mvp.frontend import dataset98 as D


def test_current_split_removed_only_training_bowl():
    old = D.previous.split()
    new = D.split()
    assert len(new["train"]) == 59 and len(new["test"]) == 39
    assert new["train"] == [o for o in old["train"] if o != D.BOWL]
    assert new["test"] == old["test"]
    items = D.catalog()
    assert len(items) == 98
    assert set(D.assets.catalog()) - set(items) == {D.BOWL, "h_ss_webcam"}
    assert "g_porcelain_coupe" not in items
    assert "ds_new_12" in new["train"] and "h_small_cookie" in new["train"]
    assert "h_big_cookie" in new["test"]
    assert D.BOWL in old["train"] and len(old["train"]) == 60
    seen = D.K.read(D.SPLIT)["test_seen_in_hundred_a_train"]
    assert len(seen) == 11 and set(seen) <= set(new["test"])


@pytest.mark.parametrize("oid", [D.BOWL, "g_porcelain_coupe", "h_ss_webcam"])
def test_no_out_of_scope_scene(oid):
    with pytest.raises(ValueError, match="98 件"):
        D.scene_assets(None, {oid: {}})


@pytest.mark.parametrize("oid", ["h_big_cookie", "h_small_cookie", "ph_crisps"])
@pytest.mark.parametrize("seed", [61001, 61002, 8002])
def test_centered_on_fixed_cube(oid, seed, monkeypatch):
    from risk_mvp import scene
    from risk_mvp.frontend import harness as H, hundred_e_jobs as W

    items = D.catalog()
    monkeypatch.setattr(H, "threshold_range", lambda o: (1, 10))
    raw = D.assets.layouts(H.layouts, items)(oid, 24, seed)
    rows = D.layouts(H.layouts, items)(oid, 24, seed)
    assert len({r["yaw_deg"] for r in rows}) == 24
    for before, after in zip(raw, rows, strict=True):
        assert before.keys() == after.keys()
        for key in before.keys() - {"shift_xy"}:
            assert after[key] == before[key]
    origin = np.array([*scene.OBJECT_XY, scene.TABLE_TOP_Z + 0.05 + 0.004])
    np.testing.assert_array_equal(W.centers(origin, rows), np.tile(origin, (24, 1)))


def test_other_placements_unchanged(monkeypatch):
    from risk_mvp.frontend import harness as H

    assert D.CENTERED == {"h_big_cookie", "h_small_cookie", "ph_crisps"}
    items = D.catalog()
    monkeypatch.setattr(H, "threshold_range", lambda o: (1, 10))
    for oid in items.keys() - D.CENTERED:
        old = D.assets.layouts(H.layouts, items)(oid, 2, 8002)
        new = D.layouts(H.layouts, items)(oid, 2, 8002)
        for a, b in zip(old, new, strict=True):
            np.testing.assert_array_equal(a["shift_xy"], b["shift_xy"])
            assert a["yaw_deg"] == b["yaw_deg"]
