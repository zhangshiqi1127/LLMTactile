"""hundred-E 的训练队列。CPU 计算下一件的抓姿时，5090 处理已经选好抓姿的物体。"""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from risk_mvp import scene
from risk_mvp.frontend import gentle99_jobs as J, dataset99 as G, dataset100 as D, censor_k as K
from risk_mvp.frontend.gentle99_jobs import H, DEV, N

ROOT = Path("outputs/risk_mvp/hundred_E")


def digest(data):
    # 不用日志中四舍五入的手腕位姿。完整 24 个环境同时影响该批的合拢时间。
    raw = json.dumps(data, sort_keys=True, allow_nan=False, default=lambda v: np.asarray(v).tolist())
    return sha256(raw.encode()).hexdigest()


def train():
    ids = G.split()["train"]
    if len(set(ids)) != 60 or D.EGG in ids:
        raise ValueError("需要固定的 60 件训练物体，蛋托场景不在开发组")
    return ids


def inputs(oid):
    if oid not in train():
        raise ValueError("禁止读取留出物体")
    path = D.mesh_path(J.ROOT, oid)
    if K.digest(path) != K.read(J.ROOT / "prepare.json")[oid]["mesh"]:
        raise ValueError(f"{oid} 的训练网格不匹配")
    return {oid: D.catalog()[oid]}, path


def geometry(oid, items, path):
    # 与 SimRunner 一样从居中网格生成观测。实际执行前逐点核对。
    with patch.dict(D.phone15.SUPPORTS, G.SUPPORTS):
        D.install(items)
    with patch.object(D.objects, "mesh_path", return_value=path):
        info = D.objects.load(oid)
    h = info["extent_m"][2]
    lift = info.get("stand", {}).get("lift", 0.0)
    center = np.array([*scene.OBJECT_XY, scene.TABLE_TOP_Z + lift + h / 2 + 0.001])
    return np.asarray(info["mesh"].convex_hull.vertices, float), center


def centers(origin, lays):
    return np.array([origin + np.array([*layout["shift_xy"], 0.0]) for layout in lays])


def choose(oid, policy, lays, view, seed):
    picker = J.PS.Picker(policy, "best")
    observations = H.first_observations(oid, lays, view, seed)
    observed = digest(observations)
    plans = []
    for obs in observations:
        p = picker.plan(obs)
        _, error = H.api.validate(p)
        if error or not 4 <= len(picker.log[-1]["needs"]) <= 8:
            raise ValueError(f"{oid} 候选异常 {error}")
        plans.append(p)
    if digest(observations) != observed:
        raise ValueError("策略修改了原始观测")
    return dict(
        plans=plans, observed=observed, picks=picker.log, key=digest([oid, seed, lays, observed, plans])
    )


def plan_batch(folder, oid):
    items, path = inputs(oid)
    policy = H.load_policy(folder / "policy.py")
    hull, origin = geometry(oid, items, path)
    for seed in DEV:
        target = folder / str(seed) / oid / "plans.json"
        if not target.exists():
            lays = D.layouts(H.layouts, items)(oid, N, seed)
            view = SimpleNamespace(hull=hull, centers=centers(origin, lays))
            J.save(target, choose(oid, policy, lays, view, seed))
    return oid


def cache_path(oid, seed, key):
    return ROOT / "cache" / oid / str(seed) / (key + ".json")


def simulate_batch(folder, oid, seeds):
    D.P.require_5090()
    items, _ = inputs(oid)
    if not seeds or not set(seeds) <= set(DEV):
        raise ValueError("仅用两个固定训练种子")
    assets = Path("ur7e_xhand_sim/generated").resolve()
    robot = (assets / "ur7e_xhand.urdf", K.read(assets / "tactile_layout.json"))
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(assets / "platform.urdf", None)),
        G.scene_assets(J.ROOT, items),
        patch.object(H, "MAX_ATTEMPTS", 1),
        patch.object(H, "hold_forces", J.pose_force),
    ):
        runner = None
        try:
            for seed in seeds:
                plan = K.read(folder / str(seed) / oid / "plans.json")
                lays = D.layouts(H.layouts, items)(oid, N, seed)
                if runner is None:
                    runner = H.SimRunner(
                        oid, lays, backend="gpu", hold="sufficient", hold_k=8, damage=False
                    )
                    J.T.check_scene(runner.sc, items[oid]["mu"])
                    if oid in D.phone15.SUPPORTS:
                        J.C.check_cookie(runner.sc)
                else:
                    # 同一网格只建场一次。每批仍为 24 个环境，episode 独立 reset。
                    runner.lays = lays
                    runner.centers = centers(runner.sc.center0, lays)
                observed = digest(H.first_observations(oid, lays, runner, seed))
                if digest([oid, seed, lays, observed, plan["plans"]]) != plan["key"]:
                    raise ValueError(f"{oid} CPU 与 5090 观测或计划不匹配")
                stream = iter(plan["plans"])
                fixed = SimpleNamespace(plan=lambda obs: next(stream))
                rows = H.evaluate_object(oid, fixed, lays, runner, seed)
                validate_rows(rows, oid)
                J.save(
                    cache_path(oid, seed, plan["key"]),
                    dict(key=plan["key"], source=folder.name, records=rows),
                )
        finally:
            if runner is not None:
                runner.sc.scene.destroy()


def validate_rows(rows, oid):
    if [(r["object"], r["layout"]) for r in rows] != [(oid, i) for i in range(N)]:
        raise ValueError(f"{oid} 摆放缺失或重复")
    for r in rows:
        if (
            r["n_attempts"] != 1
            or len(r["attempts"]) != 1
            or r["first"] != r["final"]
            or r["first"] != r["attempts"][0]["outcome"]
            or r["first"] not in H.OUTCOMES
            or r["first"] in ("broke", "abort", "policy_error", "invalid_plan")
            or "threshold_N" in r["attempts"][0]
        ):
            raise ValueError(f"{oid} 抓姿首抓记录异常")


def missing(folder, oid):
    pending = []
    for seed in DEV:
        path = folder / str(seed) / oid / "plans.json"
        if not path.exists() or not cache_path(oid, seed, K.read(path)["key"]).is_file():
            pending.append(seed)
    return pending


def results(folder, oid, seed):
    plan = K.read(folder / str(seed) / oid / "plans.json")
    cached = K.read(cache_path(oid, seed, plan["key"]))
    if (
        cached["key"] != plan["key"]
        or len(plan["plans"]) != N
        or len(plan["picks"]) != N
        or any(not 4 <= len(p["needs"]) <= 8 for p in plan["picks"])
    ):
        raise ValueError(f"{oid} 选姿记录不完整")
    validate_rows(cached["records"], oid)
    return cached["records"], plan["picks"], cached["source"]


def evaluate(folder, cpu, gpu):
    ids = train()
    pending = [o for o in ids if missing(folder, o)]
    if not pending:
        return
    scene.build()
    scene.build_platform()
    ctx = multiprocessing.get_context("spawn")
    failures = []
    # CPU 选姿与 GPU 仿真流水并行。策略版本之间必须先取得完整反馈。
    with (
        ProcessPoolExecutor(max_workers=min(cpu, len(pending)), mp_context=ctx) as planners,
        ProcessPoolExecutor(max_workers=min(gpu, len(pending)), mp_context=ctx) as sims,
    ):
        queue = {planners.submit(plan_batch, folder, oid): ("plan", oid) for oid in pending}
        done = len(ids) - len(pending)
        while queue:
            ready, _ = wait(queue, return_when=FIRST_COMPLETED)
            for f in ready:
                stage, oid = queue.pop(f)
                try:
                    f.result()
                except Exception as exc:
                    print(folder.name, oid, stage, repr(exc), flush=True)
                    failures.append(oid)
                    continue
                if stage == "plan":
                    seeds = missing(folder, oid)
                    if seeds:
                        task = sims.submit(simulate_batch, folder, oid, seeds)
                        queue[task] = ("gpu", oid)
                        continue
                done += 1
                print(folder.name, done, "/", len(ids), oid, "复用" if stage == "plan" else "完成", flush=True)
    if failures:
        raise RuntimeError(f"训练尚未完成，已保留成功批次，缺少 {failures}")
