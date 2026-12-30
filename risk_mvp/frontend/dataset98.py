"""当前 98 件抓取数据集。历史任务继续读取当时的分组和参数。"""
from pathlib import Path

import numpy as np

from risk_mvp.frontend import censor_k as K, dataset99 as previous, dataset100 as assets

SPLIT = Path("docs/dataset_98_split.json")
BOWL = "ds_ext_008_plastic_bowl"
SUPPORTS = previous.SUPPORTS
CENTERED = frozenset({"h_big_cookie", "h_small_cookie", "ph_crisps"})


def split():
    data = K.read(SPLIT)
    old = previous.split()
    train = [oid for oid in old["train"] if oid != BOWL]
    original = K.read(previous.SPLIT)
    if (
        data["source_sha256"] != K.digest(assets.TABLE)
        or data["excluded"] != [*original["excluded"], BOWL]
        or len(train) != 59
        or data["train"] != train
        or data["test"] != old["test"]
        or data["test_seen_in_hundred_a_train"] != original["test_seen_in_hundred_a_train"]
    ):
        raise ValueError("98 件名单与原分组不符，应仅从训练组排除塑料碗")
    return dict(train=train, test=data["test"])


def catalog():
    items = assets.catalog()
    return {o: items[o] for ids in split().values() for o in ids}


def layouts(original, items):
    """固定方块的中心与朝向。三件薄片仅在重置时对齐 XY，抓取后仍可自由移动。"""
    original_draw = assets.layouts(original, items)

    def draw(oid, n, seed):
        rows = original_draw(oid, n, seed)
        if oid in CENTERED:
            # 先完成原随机抽样，保持偏航、质量扰动和判损阈值不变。
            for row in rows:
                row["shift_xy"] = np.zeros(2, dtype=float)
        return rows

    return draw


def scene_assets(root, items):
    outside = set(items) - set(catalog())
    if outside:
        raise ValueError(f"不在 98 件名单中：{sorted(outside)}")
    return previous.scene_assets(root, items)
