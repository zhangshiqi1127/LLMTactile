"""hundred-K 的全训练集流水线。沿用 E 的首抓执行和整批动作缓存。"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import dataset98 as data, hundred_e_jobs as W, hundred_f as archive
from risk_mvp.frontend.hundred_e_jobs import D, DEV, H, J, K, N

ROOT = Path("outputs/risk_mvp/hundred_K")
CENTERED_ROOT = Path("outputs/risk_mvp/hundred_J")
TOTAL = 59 * len(DEV) * N
_simulate = W.simulate_batch


def train():
    return data.split()["train"]


def require_train(oid):
    if oid not in train():
        raise ValueError("仅允许 59 件训练物体")


def bounds(stand):
    if not stand:
        return None
    if not stand.get("box") or len(stand["posts"]) != 1:
        raise ValueError("支座必须是单个固定方块")
    dx, dy, h, r = stand["posts"][0]
    x, y = np.asarray(scene.OBJECT_XY) + (dx, dy)
    z = scene.TABLE_TOP_Z
    return [[x - r, y - r, z], [x + r, y + r, z + h]]


def centered(oid, seed):
    require_train(oid)
    if oid not in data.CENTERED or seed not in DEV:
        raise ValueError("仅可读取 J 的居中训练记录")
    folder = CENTERED_ROOT / str(seed) / oid
    plan = K.read(folder / "plans.json")
    result = K.read(folder / "results.json")
    if (
        plan["policy"] != archive.PARENT_SHA
        or plan["seed"] != seed
        or not np.array_equal(plan["shift_xy"], np.zeros((N, 2)))
        or result["policy"] != archive.PARENT_SHA
        or result["key"] != plan["key"]
        or result["seed"] != seed
        or result["hold"] != "sufficient"
        or result["k"] != 8
        or result["damage"]
    ):
        raise ValueError("J 的设定或动作与记录不符")
    W.validate_rows(result["records"], oid)
    return plan, result


def reuse(oid, seed, key):
    # 只有当同一次物理仿真的整批输入完全一致时才复用。评分和候选来自当前轮。
    target = ROOT / "cache" / oid / str(seed) / (key + ".json")
    if target.exists():
        return
    if oid in data.CENTERED:
        _, result = centered(oid, seed)
        source = "hundred-J"
    else:
        path = archive.PARENT / "cache" / oid / str(seed) / (key + ".json")
        if not path.is_file():
            return
        result = K.read(path)
        source = "hundred-E"
    if result["key"] == key:
        W.validate_rows(result["records"], oid)
        J.save(target, dict(key=key, records=result["records"], source=source))


def plan_batch(folder, oid):
    require_train(oid)
    items, path = W.inputs(oid)
    policy = H.load_policy(folder / "policy.py")
    hull, origin = W.geometry(oid, items, path)
    box = bounds(D.objects.CATALOG[oid].get("stand"))
    if box is not None:
        # 不把物体编号、真实位姿或摆放种子交给策略。支座不随测量中心移动。
        edited = policy

        def candidates(obs):
            return edited.candidates(dict(obs, support_box=np.asarray(box, float)))

        policy = SimpleNamespace(candidates=candidates)
    for seed in DEV:
        target = folder / str(seed) / oid / "plans.json"
        if not target.exists():
            lays = data.layouts(H.layouts, items)(oid, N, seed)
            view = SimpleNamespace(hull=hull, centers=W.centers(origin, lays))
            chosen = W.choose(oid, policy, lays, view, seed)
            J.save(target, dict(chosen, support_box=box))
        reuse(oid, seed, K.read(target)["key"])
    return oid


def simulate_batch(folder, oid, seeds):
    require_train(oid)
    check = J.T.check_scene

    def verify(sc, mu):
        check(sc, mu)
        box = bounds(sc.info.get("stand"))
        for seed in seeds:
            if box != K.read(folder / str(seed) / oid / "plans.json")["support_box"]:
                raise ValueError("仿真支座与选姿边界不一致")

    # 只替换 E 队列所见的布局入口。data.layouts 内部仍须调用原始 D.layouts。
    assets = SimpleNamespace(
        layouts=data.layouts, P=D.P, phone15=D.phone15, mesh_path=D.mesh_path, catalog=D.catalog
    )
    with patch.multiple(W, ROOT=ROOT, train=train, D=assets, G=data), patch.object(
        J.T, "check_scene", verify
    ):
        _simulate(folder, oid, seeds)


def evaluate(folder, cpu, gpu):
    # 支座多一步碰撞检查，优先入队，减少末尾等待。评分仍按原训练名单顺序。
    supports = set(data.SUPPORTS) | set(D.phone15.SUPPORTS)
    order = sorted(train(), key=lambda oid: oid not in supports)
    with patch.multiple(
        W, ROOT=ROOT, train=lambda: order, plan_batch=plan_batch, simulate_batch=simulate_batch
    ):
        W.evaluate(folder, cpu, gpu)
