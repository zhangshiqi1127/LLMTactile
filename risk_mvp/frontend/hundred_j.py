"""只复测居中的大饼干、小饼干和单片薯片。只用 E v5，逐个摆放对齐旧记录。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from functools import lru_cache
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import hundred_g_contacts as contacts, hundred_i as I, kin
from risk_mvp.frontend.hundred_i import D, H, J, K, N, SHA, W, split98

ROOT = Path("outputs/risk_mvp/hundred_J")
OLD = Path("tmp-cookie-review")
SEEDS = {"h_big_cookie": (8002,), "h_small_cookie": (61001, 61002), "ph_crisps": (61001, 61002)}
BATCHES = tuple((o, s) for o, seeds in SEEDS.items() for s in seeds)


def folder(oid, seed):
    if (oid, seed) not in BATCHES:
        raise ValueError("不在三件物体指定的五批摆放中")
    if os.getenv("FRONTEND_HOLDOUT") != "1":
        raise ValueError("本轮含测试物体，需要 FRONTEND_HOLDOUT=1")
    return ROOT / str(seed) / oid


def history():
    with (OLD / "manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = {(r["object"], int(r["seed"])): r for r in csv.DictReader(f)}
    if set(manifest) != set(BATCHES) or K.digest(OLD / "frozen.py") != SHA:
        raise ValueError("历史批次或冻结程序不符")
    old = {}
    for (o, s), entry in manifest.items():
        path = OLD / o / str(s) / "results.json"
        data = K.read(path)
        if K.digest(path) != entry["results_sha256"] or data["key"] != entry["key"]:
            raise ValueError(f"{o} {s} 旧执行记录不匹配")
        W.validate_rows(data["records"], o)
        old[o, s] = data["records"]
    return old


@contextmanager
def batch(oid, seed):
    # 仅复用 I 的单批接口。独立目录，不调用 I 的全量队列或复用逻辑。
    path = folder(oid, seed)
    with patch.multiple(I, ROOT=path.parent, SEED=seed, targets=lambda: [oid]):
        yield path


def prepare():
    import genesis as gs

    I.archive.E.X.verify()
    I.archive.parent()
    meta = K.read(I.archive.PARENT / "protocol.json")
    if (
        meta["engine"] != str(gs.__version__)
        or meta["damage"]
        or meta["attempts"] != 1
        or meta["k"] != 8
        or meta["per_seed"] != N
        or meta["files"]["hundred_e_jobs.py"] != K.digest(W.__file__)
    ):
        raise ValueError("与 E v5 的抓取设置不一致")
    groups = split98.split()
    if (
        set(SEEDS) != split98.CENTERED
        or "h_big_cookie" not in groups["test"]
        or not {"h_small_cookie", "ph_crisps"} <= set(groups["train"])
    ):
        raise ValueError("物体划分或居中名单不符")
    history()
    original = K.read(OLD / "scene.json")
    for oid, seeds in SEEDS.items():
        with batch(oid, seeds[0]):
            items, path = I.inputs(oid)
        prev = original["objects"][oid]
        size = split98.SUPPORTS.get(oid, D.phone15.SUPPORTS.get(oid))
        if (
            size != 0.05
            or K.digest(path) != prev["mesh"]
            or items[oid]["mass_kg"] != prev["nominal_mass_g"] / 1000
            or items[oid]["mu"] != prev["mu_used"]
        ):
            raise ValueError(f"{oid} 资产、物性或方块已改变")
    ROOT.mkdir(parents=True, exist_ok=True)
    K.freeze(
        ROOT / "protocol.json",
        dict(
            policy=SHA,
            engine=str(gs.__version__),
            layouts=N,
            attempts=1,
            k=8,
            damage=False,
            shift_xy=[0, 0],
            fixed_cube_m=0.05,
            seeds={k: list(v) for k, v in SEEDS.items()},
            files={
                Path(p).name: K.digest(p)
                for p in [
                    __file__,
                    I.__file__,
                    W.__file__,
                    split98.__file__,
                    split98.SPLIT,
                    contacts.__file__,
                    I.hold.__file__,
                    OLD / "manifest.csv",
                    OLD / "scene.json",
                    I.archive.PARENT / "protocol.json",
                ]
            },
        ),
    )


def measurements(oid, seed):
    with batch(oid, seed):
        items, path = I.inputs(oid)
    hull, origin = W.geometry(oid, items, path)
    lays = split98.layouts(H.layouts, items)(oid, N, seed)
    view = SimpleNamespace(centers=W.centers(origin, lays), hull=hull)
    if not np.all(view.centers[:, :2] == np.array(scene.OBJECT_XY)):
        raise ValueError("方块与物体中心未对齐")
    return lays, view


@lru_cache(maxsize=1)
def policy():
    return H.load_policy(I.archive.parent())


def choose(oid, seed, lays, view):
    folder(oid, seed)
    return W.choose(oid, policy(), lays, view, seed)


def assemble(oid, seed, lays, view, chunks):
    plans = [p for start in sorted(chunks) for p in chunks[start]["plans"]]
    picks = [p for start in sorted(chunks) for p in chunks[start]["picks"]]
    if len(plans) != N or len(picks) != N:
        raise ValueError("选姿不全")
    observed = W.digest(H.first_observations(oid, lays, view, seed))
    J.save(
        folder(oid, seed) / "plans.json",
        dict(
            policy=SHA,
            seed=seed,
            observed=observed,
            plans=plans,
            picks=picks,
            key=W.digest([oid, seed, lays, observed, plans]),
            yaw_deg=[r["yaw_deg"] for r in lays],
            shift_xy=[r["shift_xy"] for r in lays],
        ),
    )


def simulate(oid, seed):
    # 三件统一核对同一固定方块。同时读触点及两秒保持情况，不改变 E 的动作与力控。
    with (
        batch(oid, seed),
        patch.object(split98, "SUPPORTS", dict.fromkeys(SEEDS, 0.05)),
        contacts.record_contacts(),
    ):
        I.simulate(oid)


def run(cpu, gpu):
    D.P.require_5090()
    pending = [pair for pair in BATCHES if not (folder(*pair) / "results.json").exists()]
    if not pending:
        return
    scene.build()
    scene.build_platform()
    ctx = multiprocessing.get_context("spawn")
    failed = []
    with (
        ProcessPoolExecutor(max_workers=min(cpu, len(pending) * 6), mp_context=ctx) as planners,
        ProcessPoolExecutor(max_workers=min(gpu, len(pending)), mp_context=ctx) as sims,
    ):
        todo, ready, runs = {}, {}, {}
        for pair in pending:
            if (folder(*pair) / "plans.json").exists():
                runs[sims.submit(simulate, *pair)] = pair
                continue
            lays, view = measurements(*pair)
            ready[pair] = (lays, view, {})
            # 仅按 4 个摆放拆分 CPU 工作。仿真仍一批 24 个环境同时闭合。
            for start in range(0, N, 4):
                todo[planners.submit(choose, *pair, lays[start : start + 4], view)] = pair, start
        for f in as_completed(todo):
            pair, start = todo[f]
            lays, view, chunks = ready[pair]
            try:
                chunks[start] = f.result()
                if len(chunks) == N // 4:
                    assemble(*pair, lays, view, chunks)
                    runs[sims.submit(simulate, *pair)] = pair
            except Exception as exc:
                failed.append(pair)
                print("选姿失败", pair, repr(exc), flush=True)
        for f in as_completed(runs):
            try:
                f.result()
                print("已完成", runs[f], N, "次首抓", flush=True)
            except Exception as exc:
                failed.append(runs[f])
                print("执行失败", runs[f], repr(exc), flush=True)
    if failed:
        raise SystemExit(f"未完成批次 {set(failed)}，保留已有结果")


def long_axis(row):
    # 冻结策略定义的名义夹持轴与初始长向的夹角，仅作描述，绝不参与选姿。
    p = row["attempts"][0]["plan"]
    neutral = H.L.template(p["finger_set"])["palm_quaternion_wxyz"]
    axis = (kin.quat_mat(p["quat"]) @ kin.quat_mat(neutral)[0])[:2]
    yaw = np.deg2rad(row["yaw_deg"])
    return abs(axis @ [np.cos(yaw), np.sin(yaw)]) >= np.linalg.norm(axis) * np.cos(np.deg2rad(20))


def report():
    old = history()
    items = split98.catalog()
    metrics = {}
    lines = [
        "# hundred-J · 固定方块居中首抓",
        "",
        "冻结 hundred-E v5。固定 50 mm 方块，物体置于方块水平中心，保留原随机偏航及测量噪声。k=8，不判损，不重试。",
        "居中前为已有记录。两种判据使用同一批居中后的回合，原判据以 E 为准，完整离台要求连续两秒离开支撑面并有手指承力。",
        "",
        "| 物体 | 组别 | 居中前原判据 | 居中后原判据 | 变化（百分点） | 居中后完整离台 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    detail = [
        "",
        "| 物体 | 未抓到 | 合拢失联 | 提起失联 | 保持失联 | 未抬够 | 沿长向计划数（前 → 后） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for oid, seeds in SEEDS.items():
        before, after = [], []
        for s in seeds:
            with batch(oid, s) as dest:
                rows = I.read(oid)
                plans = K.read(dest / "plans.json")
            if not np.array_equal(plans["shift_xy"], np.zeros((N, 2))):
                raise ValueError("非居中批次")
            for a, b in zip(old[oid, s], rows, strict=True):
                if any(a[k] != b[k] for k in ("object", "layout", "yaw_deg", "mass_factor", "mu")):
                    raise ValueError(f"{oid} {s} 新旧摆放不匹配")
            before.extend(old[oid, s])
            after.extend(rows)
        prev = K.stats(before)
        m = I.metrics(after)
        m.update(
            old_held=prev["held"], old_long=sum(map(long_axis, before)), long=sum(map(long_axis, after))
        )
        metrics[oid] = m
        name = items[oid]["name"]
        group = "测试" if oid == "h_big_cookie" else "训练"
        n = len(after)
        lines.append(
            f"| {name} | {group} | {prev['held']}/{n} ({prev['held_pct']:.2f}%) | {m['held']}/{n} ({m['held_pct']:.2f}%) | {(m['held']-prev['held'])*100/n:+.2f} | {m['clear_held']}/{n} ({m['clear_pct']:.2f}%) |"
        )
        detail.append(
            f"| {name} | {m['missed']} | {m['lost_close']} | {m['lost_lift']} | {m['lost_hold']} | {m['no_lift']} | {m['old_long']} → {m['long']} |"
        )
    lines.extend(detail)
    lines += [
        "",
        "长向按计划夹持轴与初始长轴夹角不超过 20° 统计，不代表实际触点。",
        f"共 {len(BATCHES)*N} 次首抓。策略 `{SHA}`，完整记录在 5090 的 `{ROOT}`。",
    ]
    J.save(ROOT / "metrics.json", metrics)
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("run", "report"))
    p.add_argument("--cpu", type=int, choices=range(1, 33), default=12)
    p.add_argument("--gpu", type=int, choices=range(1, 6), default=5)
    args = p.parse_args()
    print(D.P.require_5090(), flush=True)
    prepare()
    if args.stage == "run":
        run(args.cpu, args.gpu)
    report()


if __name__ == "__main__":
    main()
