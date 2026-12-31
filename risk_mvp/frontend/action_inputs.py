"""Astra 直接控制 XHand 时，与 hundred-L 共享的抓取前输入。"""
from types import SimpleNamespace

import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import astra_action, censor_o, censor_s, hundred_l as L, oneshot_inputs
from risk_mvp.frontend.hundred_l import D, H, K, W, data


def card(oid, photo, mass_kg, extent_m, prediction, attributes):
    """只保留原始三视图信息和 ForceBelief 使用的外观判断、物体尺寸。"""
    if not np.isclose(photo["grams"], mass_kg * 1000, rtol=0, atol=0.0001):
        raise ValueError(f"{oid} 标称质量与原三视图输入不同")
    grade, confidence = prediction["grade"], prediction["confidence"]
    if (
        type(grade) is not int
        or grade not in censor_o.LABELS
        or type(confidence) not in (int, float)
        or not 0 <= confidence <= 1
    ):
        raise ValueError(f"{oid} 易碎等级或置信度不符")
    extent = np.asarray(extent_m, float)
    if extent.shape != (3,) or not np.isfinite(extent).all() or np.any(extent <= 0):
        raise ValueError(f"{oid} 尺寸无效")
    # 与 censor_c.card 一致，三边按长到短排列，不附带物体真实朝向。
    return dict(
        name=photo["name"],
        grams=photo["grams"],
        size_mm_desc=(1000 * np.sort(np.maximum(extent, 1e-3))[::-1]).tolist(),
        grade=grade,
        confidence=confidence,
        attributes=censor_s.validate(attributes),
    )


def views(ids):
    """复用原图和缓存。缺失或变化时停止，避免重问或混用历史版本。"""
    ids = tuple(ids)
    protocol = K.read(L.ROOT / "protocol.json")
    for path, key in [
        (data.SPLIT, "split"),
        (D.TABLE, "table"),
        (L.ROOT / "prepare.json", "meshes"),
        (L.ROOT / "vision.json", "vision"),
    ]:
        if K.digest(path) != protocol[key]:
            raise ValueError(f"与 hundred-L 原记录不符 {path}")
    if protocol["seeds"] != L.SEEDS or K.read(L.ROOT / "pose.json")["sha256"] != protocol["pose"]:
        raise ValueError("hundred-L 摆放种子或抓姿版本不符")
    vision = K.read(L.ROOT / "vision.json")
    for name in ("grades5.json", "attributes.json"):
        if K.digest(L.ROOT / name) != vision[name]:
            raise ValueError(f"视觉输入已变化 {name}")
    grades = K.read(L.ROOT / "grades5.json")
    attrs = K.read(L.ROOT / "attributes.json")
    ready = K.read(L.ROOT / "prepare.json")
    items = data.catalog()
    if not set(ids) <= items.keys():
        raise ValueError("存在 hundred-L 分组以外的物体")
    original, photos, images = oneshot_inputs.views(ids)
    cards = {
        o: card(o, original[o], items[o]["mass_kg"], ready[o]["extent_m"], grades[o], attrs[o]) for o in ids
    }
    return cards, photos, images


def with_support(obs, box):
    """仅当原抓姿程序也收到固定方块边界时提供。"""
    if box and K.read(L.ROOT / "pose.json")["selected"] == "hundred_K":
        return [dict(x, support_box=box) for x in obs]
    return obs


def observations(oid, item, mesh, n, seed):
    """复用原观测，正式摆放还要与 L 的原记录逐批核对。"""
    items = {oid: item}
    hull, origin = W.geometry(oid, items, mesh)
    if oid == D.EGG:
        _, egg = D.egg_stand.poses((*scene.OBJECT_XY, scene.TABLE_TOP_Z))
        origin = np.asarray(egg["pos"])
    lays = data.layouts(H.layouts, items)(oid, n, seed)
    view = SimpleNamespace(hull=hull, centers=W.centers(origin, lays))
    obs = H.first_observations(oid, lays, view, seed)
    box = L.jobs.bounds(D.objects.CATALOG[oid].get("stand"))
    if seed in L.SEEDS.values():
        ref = K.read(L.plan_path(oid, seed))
        measured = W.digest(obs)
        # 原动作只用于核对摘要，不进入模型输入。L 的原始观测摘要不含固定方块。
        if (
            measured != ref["observed"]
            or box != ref["support_box"]
            or W.digest([oid, seed, lays, measured, ref["plans"]]) != ref["key"]
        ):
            raise ValueError(f"{oid} 摆放、观测或支座与 L 不一致")
    return lays, with_support(obs, box)


def check():
    """只在现有缓存上核对输入，不请求 Astra，不启动仿真。"""
    items = data.catalog()
    cards, photos, images = views(items)
    if K.digest(D.egg_stand.BASE) != K.read(L.SOURCE / "protocol.json")["stand"]:
        raise ValueError("鸡蛋托座与原记录不符")
    tests = {}
    ready = K.read(L.ROOT / "prepare.json")
    for group, ids in data.split().items():
        total = boxes = 0
        for oid in ids:
            mesh = D.mesh_path(L.SOURCE, oid)
            if K.digest(mesh) != ready[oid]["mesh"]:
                raise ValueError(f"{oid} 物体网格与 L 不一致")
            seed = L.SEEDS[group]
            lays, batch = observations(oid, items[oid], mesh, L.N, seed)
            path = L.plan_path(oid, seed)
            key = K.read(path.with_name("verified.json"))
            if (
                key != K.read(path)["key"]
                or len(batch) != L.N
                or [x["layout"] for x in lays] != list(range(L.N))
            ):
                raise ValueError(f"{oid} 未匹配原执行的完整摆放")
            if group == "test":
                tests[oid] = dict(
                    layouts=lays, obs=batch, key=key, card=cards[oid], photo=photos[oid], image=images[oid]
                )
            for obs in batch:
                astra_action.prompt(obs, cards[oid])
                total += 1
                boxes += int("support_box" in obs)
        print(group, len(ids), "件，核对摆放", total, "含固定方块", boxes)
    return tests
