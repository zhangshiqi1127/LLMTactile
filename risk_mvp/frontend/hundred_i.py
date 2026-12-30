"""冻结的 hundred-E v5 独立首抓。只评 98 件名单中的 39 件测试物体。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from risk_mvp import scene
from risk_mvp.frontend import dataset98 as split98, hundred_f as archive, hundred_h_hold as hold
from risk_mvp.frontend.hundred_e_jobs import D, J, K, H, N
from risk_mvp.frontend import hundred_e_jobs as W

# 上一次评测已完成，居中版使用独立目录。其余物体可以只读复用原结果。
ROOT = Path("outputs/risk_mvp/hundred_I/centered")
ORIGINAL_FILES = {
    "hundred_i.py": "b916c381dca0325435da1385209b02244bf07ff09edc09192ae3442e8da1a476",
    "dataset98.py": "0356567182c67617e415bfda3a1f873cfafe4460c35a35409612063c7904ff17",
}
SEED = J.SEEDS["test"]
SHA = archive.PARENT_SHA


def targets():
    if os.getenv("FRONTEND_HOLDOUT") != "1":
        raise ValueError("需要显式授权测试组 FRONTEND_HOLDOUT=1")
    return split98.split()["test"]


def inputs(oid):
    if oid not in targets():
        raise ValueError("只允许 39 件测试物体")
    path = D.mesh_path(J.ROOT, oid)
    if K.digest(path) != K.read(J.ROOT / "prepare.json")[oid]["mesh"]:
        raise ValueError(f"{oid} 的网格与准备记录不一致")
    return {oid: split98.catalog()[oid]}, path


def prepare():
    import genesis as gs

    archive.E.X.verify()
    policy = archive.parent()
    ids = targets()
    source = K.read(archive.PARENT / "protocol.json")
    if (
        source["engine"] != str(gs.__version__)
        or source["k"] != 8
        or source["damage"]
        or source["attempts"] != 1
        or source["per_seed"] != N
        or source["meshes"] != K.digest(J.ROOT / "prepare.json")
        or source["inputs"] != K.digest(J.ROOT / "protocol.json")
        or source["files"]["hundred_e_jobs.py"] != K.digest(W.__file__)
    ):
        raise ValueError("与 E 的独立抓取条件不同")
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        policy=K.digest(policy),
        source=K.digest(archive.PARENT / "protocol.json"),
        split=K.digest(split98.SPLIT),
        objects=ids,
        seed=SEED,
        layouts=N,
        hold="sufficient",
        k=8,
        damage=False,
        attempts=1,
        engine=str(gs.__version__),
        files={Path(p).name: K.digest(p) for p in (__file__, split98.__file__, hold.__file__, W.__file__)},
    )
    K.freeze(ROOT / "protocol.json", protocol)
    reuse_unchanged(protocol)
    for oid in ids:
        inputs(oid)
    print("已确认 E 第 5 轮、39 件测试网格，种子", SEED, flush=True)


def reuse_unchanged(protocol):
    previous = ROOT.parent / "protocol.json"
    if not previous.is_file():
        return
    expected = dict(protocol, files={**protocol["files"], **ORIGINAL_FILES})
    if K.read(previous) != expected:
        raise ValueError("历史评测条件改变，不能直接复用")
    for oid in protocol["objects"]:
        if oid in split98.CENTERED:
            continue
        old, new = ROOT.parent / oid, ROOT / oid
        if not new.exists() and (old / "results.json").is_file() and (old / "plans.json").is_file():
            new.symlink_to(old.resolve(), target_is_directory=True)


def plan(oid):
    items, path = inputs(oid)
    policy = archive.parent()
    hull, origin = W.geometry(oid, items, path)
    if oid == D.EGG:
        _, egg = D.egg_stand.poses((*scene.OBJECT_XY, scene.TABLE_TOP_Z))
        origin = np.asarray(egg["pos"])
    lays = split98.layouts(H.layouts, items)(oid, N, SEED)
    view = SimpleNamespace(centers=W.centers(origin, lays), hull=hull)
    chosen = W.choose(oid, H.load_policy(policy), lays, view, SEED)
    J.save(ROOT / oid / "plans.json", dict(chosen, policy=SHA, seed=SEED))
    return oid


def simulate(oid):
    D.P.require_5090()
    items, _ = inputs(oid)
    archive.parent()
    folder = ROOT / oid
    p = K.read(folder / "plans.json")
    if p["policy"] != SHA or p["seed"] != SEED or len(p["plans"]) != N:
        raise ValueError("选姿记录与 E 版本或摆放不符")
    assets = Path("ur7e_xhand_sim/generated").resolve()
    robot = (assets / "ur7e_xhand.urdf", K.read(assets / "tactile_layout.json"))
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(assets / "platform.urdf", None)),
        split98.scene_assets(J.ROOT, items),
        patch.object(H, "MAX_ATTEMPTS", 1),
        patch.object(H, "hold_forces", J.pose_force),
    ):
        lays = split98.layouts(H.layouts, items)(oid, N, SEED)
        runner = H.SimRunner(oid, lays, backend="gpu", hold="sufficient", hold_k=8, damage=False)
        try:
            J.T.check_scene(runner.sc, items[oid]["mu"])
            if oid in split98.SUPPORTS:
                J.C.check_cookie(runner.sc)
            observed = W.digest(H.first_observations(oid, lays, runner, SEED))
            if W.digest([oid, SEED, lays, observed, p["plans"]]) != p["key"]:
                raise ValueError(f"{oid} 实际观测与选姿输入不同")
            stream = iter(p["plans"])
            # 只增加同一回合的读数，保持 E 的手势、施力、接触反馈和原始成功判据。
            fixed = SimpleNamespace(plan=lambda obs: next(stream))
            with hold.record_hold():
                rows = hold.F._evaluate_object(oid, fixed, lays, runner, SEED)
            check(rows, oid)
            J.save(
                folder / "results.json",
                dict(
                    key=p["key"], policy=SHA, seed=SEED, hold="sufficient", k=8, damage=False, records=rows
                ),
            )
        finally:
            runner.sc.scene.destroy()


def check(rows, oid):
    W.validate_rows(rows, oid)
    for row in rows:
        result = row["hold_check"]
        if result["hz"] != 60 or result["frames"] != 120 or len(result["trace"]) != 120:
            raise ValueError(f"{oid} 保持阶段记录不全")
        if "force_module" in row["attempts"][0]:
            raise ValueError("本轮不接入 ForceBelief")


def read(oid):
    folder = ROOT / oid
    p = K.read(folder / "plans.json")
    data = K.read(folder / "results.json")
    if (
        data["policy"] != SHA
        or p["policy"] != SHA
        or data["seed"] != SEED
        or p["seed"] != SEED
        or data["key"] != p["key"]
        or data["damage"]
        or data["k"] != 8
        or data["hold"] != "sufficient"
        or len(p["plans"]) != N
        or len(p["picks"]) != N
        or any(not 4 <= len(x["needs"]) <= 8 for x in p["picks"])
    ):
        raise ValueError(f"{oid} 结果与选姿或协议不符")
    check(data["records"], oid)
    return data["records"]


def evaluate(cpu, gpu):
    pending = [o for o in targets() if not (ROOT / o / "results.json").is_file()]
    if not pending:
        return
    scene.build()
    scene.build_platform()
    ctx = multiprocessing.get_context("spawn")
    failed = []
    with (
        ProcessPoolExecutor(max_workers=min(cpu, len(pending)), mp_context=ctx) as planners,
        ProcessPoolExecutor(max_workers=min(gpu, len(pending)), mp_context=ctx) as sims,
    ):
        todo = {}
        runs = {}
        for o in pending:
            if (ROOT / o / "plans.json").exists():
                runs[sims.submit(simulate, o)] = o
            else:
                todo[planners.submit(plan, o)] = o
        for f in as_completed(todo):
            try:
                o = f.result()
                runs[sims.submit(simulate, o)] = o
            except Exception as exc:
                failed.append(todo[f])
                print("选姿失败", todo[f], repr(exc), flush=True)
        for f in as_completed(runs):
            try:
                f.result()
                print("已完成", runs[f], flush=True)
            except Exception as exc:
                failed.append(runs[f])
                print("执行失败", runs[f], repr(exc), flush=True)
    if failed:
        raise SystemExit(f"结果不全，保留已完成物体。失败物体 {failed}")


def metrics(rows):
    m = K.stats(rows)
    m["clear_held"] = sum(r["hold_check"]["held"] for r in rows)
    m["clear_pct"] = 100 * m["clear_held"] / len(rows)
    return m


def report():
    ids = targets()
    seen = set(K.read(split98.SPLIT)["test_seen_in_hundred_a_train"])
    if len(seen) != 11 or not seen < set(ids):
        raise ValueError("历史训练标记不符")
    items = split98.catalog()
    parts = {oid: read(oid) for oid in ids}
    groups = {
        "测试组": ids,
        "其中早期训练过": [o for o in ids if o in seen],
        "其余测试物体": [o for o in ids if o not in seen],
    }
    totals = {k: metrics([r for o in members for r in parts[o]]) for k, members in groups.items()}
    all_test = totals["测试组"]
    if all_test["n"] != 39 * N or all_test["abort"] or all_test["broke"]:
        raise ValueError("测试集记录不完整")
    lines = [
        "# hundred-I · 冻结 PoseCoder 独立测试",
        "",
        f"39 件测试物体首抓拿稳 {all_test['held']}/{all_test['n']}（{all_test['held_pct']:.2f}%）。",
        f"E 第 5 轮 `{SHA}`。种子 {SEED}，每件 {N} 次，k=8，关闭判损，不重试，软体按刚体仿真。",
        "本次大饼干与固定方块同心，仅饼干绕中心随机旋转。",
        "主指标沿用 E 的判据。59 件训练物体按原摆放得到的历史开发成绩为 2284/2832（80.65%），本轮未重跑训练组。",
        "完整离台列单独统计同一回合的 2 秒记录，不能与原判据混算。早期训练过的 11 件属于起点策略的历史训练组。其余 28 件也参加过历史评测。",
        "",
        "| 分组 | 物体数 | 拿稳 | 掉落 | 未抓到 | 完整离台拿稳 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, m in totals.items():
        lines.append(
            f"| {k} | {len(groups[k])} | {m['held']}/{m['n']} ({m['held_pct']:.2f}%) | {m['dropped']} | {m['missed']} | {m['clear_held']}/{m['n']} ({m['clear_pct']:.2f}%) |"
        )
    lines += [
        "",
        "| 物体 | 早期训练过 | 拿稳/24 | 掉落 | 未抓到 | 提前触碰 | 手指未触及 | 提起失联 | 完整离台拿稳/24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    individual = {}
    for o, rows in parts.items():
        m = individual[o] = metrics(rows)
        name = items[o]["name"] + ("（按刚体）" if items[o]["model"] == "fem" else "")
        lines.append(
            f"| {name} | {'是' if o in seen else '否'} | {m['held']} | {m['dropped']} | {m['missed']} | {m['pre_touch']} | {m['never_touched']} | {m['lost_lift']} | {m['clear_held']} |"
        )
    lines += ["", f"完整数据保存在 5090 的 `{ROOT}`。"]
    J.save(ROOT / "metrics.json", dict(groups=totals, objects=individual))
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    print(lines[2], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "report"])
    parser.add_argument("--cpu", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--gpu", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    targets()
    print(D.P.require_5090(), flush=True)
    prepare()
    if args.stage == "run":
        evaluate(args.cpu, args.gpu)
    report()


if __name__ == "__main__":
    main()
