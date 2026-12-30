"""仅核对名单、历史记录和场景入口，不加载仿真。"""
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
