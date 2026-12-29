"""新版 60/39 的并行单物体执行器。开发、固定力采集、Full 使用独立进程池。"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_mvp.frontend import (
    hundred as A,
    dataset99 as G,
    dataset100 as D,
    censor_k as K,
    harness as H,
    contact_b as T,
    hundred_c as C,
    pose_select as PS,
)

ROOT = Path("outputs/risk_mvp/hundred_D")
WORK = ROOT / "pose_dev" / "policy.py"
FROZEN = ROOT / "frozen.py"
DEV = (61001, 61002)
COLLECT = 61003
SEEDS = {"train": 7002, "test": 8002}
N = 24
HOLDS = {"dev": "sufficient", "data": "plan", "eval": "moduleB_fb_q"}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, default=lambda v: np.asarray(v).tolist(), allow_nan=False)
        + "\n"
    )
    tmp.replace(path)


def batch_rows(oid, policy, lays, runner, seed, levels):
    """共用物体和手势，把每档的 24 个环境一次送给 Genesis。"""
    count = len(lays)
    expanded = {}

    def solve(plans):
        if len(plans) != count:
            raise ValueError(f"{oid} 存在无效抓姿")
        if not expanded:
            for block, key in enumerate(levels):
                force = A.C.fixed_hold(K.LEVELS[key])
                for i, p in plans.items():
                    targets = force(p["forces"], p["finger_set"], None, None)
                    expanded[block * count + i] = dict(p, forces=targets)
            outcomes.update(runner.run(expanded))
        return {i: outcomes[block_index * count + i] for i in plans}

    outcomes = {}
    proxy = SimpleNamespace(hull=runner.hull, centers=runner.centers[:count], run=solve)
    # 用同一测量和同一原始计划记录各档。实际指令写在 forces_used 中。
    raw = [policy.plan(obs) for obs in H.first_observations(oid, lays, proxy, seed)]
    results = {}
    for block_index, name in enumerate(levels):
        iterator = iter(raw)
        fixed = SimpleNamespace(plan=lambda obs: next(iterator))
        results[name] = H.evaluate_object(oid, fixed, lays, proxy, seed)
    return results


def folder(stage, policy, seed, oid):
    if stage == "dev":
        return ROOT / "dev" / K.digest(policy) / str(seed) / oid
    return ROOT / "parts" / stage / oid


def check_part(path, stage, oid, seed, policy, level=None):
    data = K.read(path / "results.json")
    rows = A.read_run(path, [oid], seed, stage != "dev", policy, N)
    if data["hold"] != HOLDS[stage]:
        raise ValueError(f"{path} 力控模式不符")
    if len(data["picks"]) != N or any(not 4 <= len(t["needs"]) <= 8 for t in data["picks"]):
        raise ValueError(f"{path} 候选不完整")
    if stage == "data":
        for r in rows:
            att = r["attempts"][0]
            if att["forces_used"]["thumb"] != K.LEVELS[level]:
                raise ValueError(f"{path} 力档不符")
    if stage == "eval" and (
        data["force"] != K.digest(ROOT / "force.json") or not (path / "signals.npz").exists()
    ):
        raise ValueError(f"{path} 力控或轨迹异常")
    return rows


def pose_force(forces, finger_set, mass, mu, k):
    return A.pose_force(forces, finger_set, mass, max(mu, D.HAND_MU), k)


def save_signals(path, runner, rows):
    # 只保留此次首抓的轨迹；平均力按保持阶段、施力指和时刻计算。
    import pickle

    oid = rows[0]["object"]
    if set(runner.traces) != set(range(N)):
        raise ValueError(f"{oid} 轨迹不全")
    for row in rows:
        trace = runner.traces[row["layout"]]
        hold = trace["fn"][np.asarray(trace["phase"]) == "hold"]
        row["mean_hold_N"] = float(hold.mean()) if len(hold) else None
    # 复用已验证的轨迹打包器。临时目录只放本次回合，由打包器读取。
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=path) as tmp:
        root = Path(tmp)
        (root / "traces").mkdir()
        with (root / "traces" / f"{oid}.pkl").open("wb") as f:
            pickle.dump(runner.traces, f)
        save(root / "results.json", dict(records=rows))
        D.phone15.cmd_signals(SimpleNamespace(run=root))
        (root / "signals.npz").replace(path / "signals.npz")


def execute(stage, oid, seed, policy, levels):
    from risk_mvp import scene

    items = D.catalog()
    item = items[oid]
    path = folder(stage, policy, seed, oid)
    path.mkdir(parents=True, exist_ok=True)
    ready = K.read(ROOT / "prepare.json")[oid]
    if K.digest(D.mesh_path(ROOT, oid)) != ready["mesh"]:
        raise ValueError(f"{oid} 网格改变")
    assets = Path("ur7e_xhand_sim/generated").resolve()
    robot = (assets / "ur7e_xhand.urdf", K.read(assets / "tactile_layout.json"))
    dev = stage == "dev"
    full = stage == "eval"
    props = K.read(ROOT / "translator.json")[oid] if full else None
    hold = HOLDS[stage]
    if not dev:
        A.C.install_sustained()
    loop = A.N.need_loop(K.read(ROOT / "need.json")) if full else A.FB.FBLoop
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(assets / "platform.urdf", None)),
        G.scene_assets(ROOT, {oid: item}),
        patch.object(H, "MAX_ATTEMPTS", 1),
        patch.object(H, "hold_forces", pose_force),
        patch.object(A.FB, "belief_quantile", A.R.with_margin),
        patch.object(A.FB, "FBLoop", loop),
    ):
        lays = D.layouts(H.layouts, items)(oid, N, seed)
        picker = PS.Picker(H.load_policy(policy), "best")
        runner = H.SimRunner(
            oid,
            lays * len(levels) if levels else lays,
            backend="gpu",
            hold=hold,
            hold_k=8 if dev else H.HOLD_K,
            damage=not dev,
            astra=props,
            trace=full,
        )
        try:
            T.check_scene(runner.sc, item["mu"])
            if oid in G.SUPPORTS or oid == "ph_crisps":
                C.check_cookie(runner.sc)
            results = (
                batch_rows(oid, picker, lays, runner, seed, levels)
                if levels
                else {None: H.evaluate_object(oid, picker, lays, runner, seed)}
            )
            for level, rows in results.items():
                dest = path / level if level else path
                if full:
                    save_signals(dest, runner, rows)
                save(
                    dest / "results.json",
                    dict(
                        policy_md5=H.file_md5(policy),
                        seed=seed,
                        damage=not dev,
                        records=rows,
                        picks=picker.log,
                        hold=hold,
                        force=K.digest(ROOT / "force.json") if full else None,
                        astra=props,
                    ),
                )
                check_part(dest, stage, oid, seed, policy, level)
        finally:
            runner.sc.scene.destroy()


def pending(stage, ids, seeds, policy, pack):
    tasks = []
    for oid in ids:
        for seed in seeds:
            part = folder(stage, policy, seed, oid)
            if stage == "data":
                missing = []
                for name in K.LEVELS:
                    if (part / name / "results.json").exists():
                        check_part(part / name, stage, oid, seed, policy, name)
                    else:
                        missing.append(name)
                for i in range(0, len(missing), pack):
                    tasks.append((stage, oid, seed, policy, missing[i : i + pack]))
            elif (part / "results.json").exists():
                check_part(part, stage, oid, seed, policy)
            else:
                tasks.append((stage, oid, seed, policy, []))
    return tasks


def job(stage, oid, seed, policy, levels):
    # 进程池内每个进程单独绑定显卡，任何执行入口都不允许开发时访问留出物体。
    D.P.require_5090()
    split = G.split()
    if oid not in split["train"] + split["test"] or stage not in HOLDS or bool(levels) != (stage == "data"):
        raise ValueError("物体或任务阶段不符")
    if stage == "eval":
        expected = SEEDS["train" if oid in split["train"] else "test"]
        if seed != expected or (oid in split["test"] and os.getenv("FRONTEND_HOLDOUT") != "1"):
            raise ValueError("未授权的评测种子或分组")
    elif oid not in split["train"] or seed not in (DEV if stage == "dev" else (COLLECT,)):
        raise ValueError("训练只能使用新版 60 件")
    execute(stage, oid, seed, policy, levels)


def parallel(tasks, jobs):
    if not tasks:
        return
    from risk_mvp import scene

    # 生成一次共享 URDF。子进程只读，不竞争写同一个文件。
    scene.build()
    scene.build_platform()
    failures = []
    with ProcessPoolExecutor(
        max_workers=min(len(tasks), jobs), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        todo = {pool.submit(job, *task): task for task in tasks}
        for n, f in enumerate(as_completed(todo), 1):
            stage, o, seed, _, levels = todo[f]
            try:
                f.result()
                print(stage, n, "/", len(tasks), o, seed, levels, flush=True)
            except Exception as exc:
                print(f"失败 {stage} {o} {seed} {levels}: {exc!r}", flush=True)
                failures.append((o, seed, levels))
    if failures:
        raise SystemExit(f"未完成 {len(failures)} 个批次，保留已完成部分")
