"""hundred-C 后的划分。只用于后续开发，旧版评测仍读 dataset100。"""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager

from risk_mvp.frontend import dataset100 as D, hundred_b as B, censor_k as K

SPLIT = Path("docs/dataset_99_split.json")
# 沿用单片薯片的固定方块，旧实验的摆放清单保持不变。
SUPPORTS = dict.fromkeys(
    (*B.COOKIES, "ds_new_14", "ds_bread_sesame_ring"), D.phone15.SUPPORTS["ph_crisps"]
)


def split():
    data = K.read(SPLIT)
    if data["source_sha256"] != K.digest(D.TABLE):
        raise ValueError("物体参数已变化，请核对新版划分")
    train, test = data["train"], data["test"]
    if (
        len(train) != 71
        or len(test) != 28
        or data["excluded"] != [B.EXCLUDED]
        or set(train + test) != set(D.catalog()) - {B.EXCLUDED}
        or "h_small_cookie" not in train
        or "h_big_cookie" not in test
    ):
        raise ValueError("99 件训练和测试划分不一致")
    return dict(train=train, test=test)


@contextmanager
def scene_assets(root, items):
    """大小饼干、粗蛋卷和芝麻面包圈使用与薯片相同的支座。"""
    with patch.dict(D.phone15.SUPPORTS, SUPPORTS), D.scene_assets(root, items):
        yield
