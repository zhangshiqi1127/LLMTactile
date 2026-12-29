"""hundred-C 后的划分。只用于后续开发，旧版评测仍读 dataset100。"""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager

from risk_mvp.frontend import dataset100 as D, hundred_b as B, censor_k as K

SPLIT = Path("docs/dataset_99_split.json")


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
    """训练与评测中的薄饼干都沿用薯片的支座。"""
    from risk_mvp import scene
    from risk_mvp.frontend import harness
    from risk_mvp.frontend.policies.end_pinch import EndPinchPolicy

    original = harness.load_policy

    def load_policy(path):
        return EndPinchPolicy(
            original(path), scene.TABLE_TOP_Z, scene.OBJECT_XY, D.phone15.SUPPORTS["ph_crisps"]
        )

    with (
        patch.dict(D.phone15.SUPPORTS, B.SUPPORTS),
        patch.object(harness, "load_policy", load_policy),
        D.scene_assets(root, items),
    ):
        yield
