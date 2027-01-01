"""bodex-E：使用 bodex-D 的抓取策略，按冻结方法的测试摆放和五指判据执行。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
import trimesh

from risk_mvp import scene
from risk_mvp.baselines.robustdexgrasp import protocol as five, report as reference
from risk_mvp.frontend import bodex_c as C, bodex_d as prior, bodex_e_eval as E, action_inputs
from risk_mvp.frontend.bodex_c import P, X
from risk_mvp.frontend.gentle99_jobs import save
from risk_mvp.frontend.hundred_l import D, K, W, data
from risk_mvp.baselines.robustdexgrasp.protocol import N, SEED, L

ROOT = Path("outputs/risk_mvp/bodex_E")
PLANNER = Path(__file__).with_name("bodex_e_planner.py")


def targets():
    ids = data.split()["test"]
    if len(set(ids)) != 39 or len(ids) != 39 or (N, SEED) != (24, 8002) or L.SEEDS["test"] != SEED:
        raise ValueError("需要原 39 件、测试种子 8002 和每件 24 个摆放")
    return ids


def fixtures(items):
    # 与物理场景相同的固定支座。托座保留开口，不取凸包。
    out = {}
    for oid in items:
        h = data.SUPPORTS.get(oid, D.phone15.SUPPORTS.get(oid))
        if h:
            out[oid] = dict(
                cuboid=dict(
                    stand=dict(
                        dims=[h] * 3, pose=[*scene.OBJECT_XY, scene.TABLE_TOP_Z + h / 2, 1.0, 0.0, 0.0, 0.0]
                    )
                )
            )
        if oid == D.EGG:
            pose, _ = D.egg_stand.poses((*scene.OBJECT_XY, scene.TABLE_TOP_Z))
            mesh = trimesh.load(D.egg_stand.BASE, force="mesh", process=False)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            path = ROOT / "egg_support.obj"
            mesh.export(str(path), include_texture=False, include_color=False)
            out[oid] = dict(
                mesh=dict(
                    fixture=dict(
                        file_path=str(path.resolve()), scale=[1.0] * 3, pose=[*pose["pos"], *pose["quat"]]
                    )
                )
            )
    return out


def check_inputs():
    five.verify_assets()
    ids = targets()
    if K.digest(D.egg_stand.BASE) != K.read(L.SOURCE / "protocol.json")["stand"]:
        raise ValueError("托座资产与 L 不符")
    ready = K.read(L.ROOT / "prepare.json")
    items = data.catalog()
    batches = {}
    for oid in ids:
        mesh = D.mesh_path(L.SOURCE, oid)
        if K.digest(mesh) != ready[oid]["mesh"]:
            raise ValueError(f"{oid} 网格与冻结评测不符")
        # 仅核对 L 记录的几何和原摆放。原方法的输入点云和计划都不交给 BODex。
        lays, _ = action_inputs.observations(oid, items[oid], mesh, N, SEED)
        plan = L.plan_path(oid, SEED)
        key = K.read(plan.with_name("verified.json"))
        if key != K.read(plan)["key"] or [a["layout"] for a in lays] != list(range(N)):
            raise ValueError(f"{oid} 缺少完整摆放")
        frozen = K.read(five.ROOT / "ours" / oid / "score.json")
        if (
            frozen["key"] != key
            or frozen["seed"] != SEED
            or frozen["oid"] != oid
            or [(r["layout"], r["threshold_N"]) for r in frozen["rows"]]
            != [(r["layout"], r["threshold_N"]) for r in lays]
        ):
            raise ValueError(f"{oid} 与五指复评的摆放或损伤阈值不符")
        batches[oid] = dict(layouts=lays, key=key, mesh=ready[oid]["mesh"], reference=W.digest(frozen))
    return batches


def prepare():
    batches = check_inputs()
    if not X.DEFAULT_PYTHON.is_file():
        raise FileNotFoundError("缺少已用于 bodex-D 的规划环境")
    # 复用 D 的只读上游副本、安装变换和碰撞几何，不写 C、D 的目录。
    old = K.read(prior.ROOT / "protocol.json")
    mount = K.read(prior.ROOT / "mount.json")
    if (
        old["ultra"] != P.ULTRA
        or old["solver"] != X.backend.REV
        or old["mode"] != P.HAND
        or old["candidates"] != P.COUNT
        or old["height"] != scene.TABLE_TOP_Z
    ):
        raise ValueError("与 bodex-D 规划配置不一致")
    scene.build()
    scene.build_platform()
    for p in (C.ROBOT, Path(C.__file__), C.PLANNER, Path(P.__file__), Path(scene.__file__), D.TABLE):
        if K.digest(p) != old["files"][p.name]:
            raise ValueError(f"与 bodex-D 版本不符 {p}")
    for p in (prior.PLANNER, Path(prior.M.__file__)):
        if K.digest(p) != mount["files"][p.name]:
            raise ValueError(f"安装件接口与 D 不符 {p}")
    for name, digest in P.FILES.items():
        src = prior.ROOT / "upstream" / name
        if K.digest(src) != digest:
            raise ValueError(f"上游文件与 D 不符 {name}")
        (ROOT / "upstream").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, ROOT / "upstream" / name)
    wrist = P.prepare_arm(
        ROOT / "upstream", ROOT / "arm", C.ROBOT, C.A.SOURCE / C.A.HAND, X.backend.AXES, scene.ARM_JOINTS
    )
    np.testing.assert_allclose(wrist, old["base_to_wrist"], atol=1e-9)
    K.freeze(ROOT / "mount.json", {key: mount[key] for key in ("height", "parts", "balls")})
    stamp = dict(
        old,
        objects=list(batches),
        n=N,
        seed=SEED,
        lift_m=E.LIFT_M,
        hold_ticks=E.HOLD_TICKS,
        lift_ticks=E.LIFT_TICKS,
        fixtures=fixtures(batches),
        attempts=1,
        mount_digest=K.digest(ROOT / "mount.json"),
        source=K.digest(L.ROOT / "protocol.json"),
        inputs={
            oid: dict(
                key=b["key"], layouts=W.digest(b["layouts"]), mesh=b["mesh"], reference=b["reference"]
            )
            for oid, b in batches.items()
        },
        evaluation_files={
            Path(p).name: K.digest(p)
            for p in (
                __file__,
                PLANNER,
                E.__file__,
                five.__file__,
                E.lift_trace.__file__,
                D.__file__,
                data.__file__,
                E.slip_reflex.__file__,
            )
        },
    )
    path = E.lift_trace.protocol_path(
        ROOT,
        stamp,
        "evaluation_files",
        {
            "bodex_e.py": "f70d37a9f2d9f766c5c5c3be8147827e036b1cc05fc4614eb4cd9950befed0a4",
            "bodex_e_eval.py": "80198692cbfd314430029082165f8a2976b15a8c5e10d9fe90fea7f0f5c3bf7f",
        },
    )
    K.freeze(path, stamp)
    for oid, b in batches.items():
        save(ROOT / oid / "layouts.json", b["layouts"])
    return stamp


def layout_inputs(oid, stamp):
    if oid not in targets() or stamp["objects"] != targets() or stamp["seed"] != SEED or stamp["n"] != N:
        raise ValueError("仅允许 39 件测试组")
    lays = K.read(ROOT / oid / "layouts.json")
    if [l["layout"] for l in lays] != list(range(N)) or W.digest(lays) != stamp["inputs"][oid]["layouts"]:
        raise ValueError(f"{oid} 摆放不匹配")
    return lays


def verify(oid, lay, entry):
    dest = ROOT / oid / str(lay["layout"])
    if not (dest / "result.json").exists():
        return None
    r = K.read(dest / "result.json")
    if (
        r["object"] != oid
        or r["seed"] != SEED
        or r["key"] != entry["key"]
        or r["candidates"] != K.digest(dest / "candidates.npz")
        or r["selection"] != K.digest(dest / "selection.json")
    ):
        raise ValueError("摆放、候选或选姿文件不匹配")
    with np.load(dest / "five.npz", allow_pickle=False) as raw:
        score = E.score(r, lay, **raw)
    if score != r["score"]:
        raise ValueError("五指轨迹无法重算")
    return r


def worker(oid):
    D.P.require_5090()
    if os.getenv("FRONTEND_HOLDOUT") != "1":
        raise ValueError("未启用正式评测入口")
    meta = K.read(ROOT / "protocol.json")
    lays = layout_inputs(oid, meta)
    folder = ROOT / oid
    item = data.catalog()[oid]
    entry = meta["inputs"][oid]
    if (
        K.digest(D.mesh_path(L.SOURCE, oid)) != entry["mesh"]
        or K.digest(ROOT / "mount.json") != meta["mount_digest"]
    ):
        raise ValueError("网格或安装件几何已变")
    robot = (C.ROBOT, K.read(C.ROBOT.parent / "tactile_layout.json"))
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(C.ROBOT.parent / "platform.urdf", None)),
        patch.object(C, "PLANNER", PLANNER),
        data.scene_assets(L.SOURCE, {oid: item}),
    ):
        sc = scene.GraspScene(oid, 1, backend="gpu")
        try:
            X.C.T.check_scene(sc, item["mu"])
            if oid in D.phone15.SUPPORTS:
                X.C.check_cookie(sc)
            if oid == D.EGG and not hasattr(sc, "fixture"):
                raise ValueError("缺少鸡蛋托座")
            sc.home[6:] = P.HOME
            C.asset(folder, sc.info["mesh"])
            with C.planner(folder) as request:
                for lay in lays:
                    i = lay["layout"]
                    dest = folder / str(i)
                    if verify(oid, lay, entry) is not None:
                        continue
                    row, raw = E.execute(sc, folder, lay, request, meta)
                    row.update(
                        seed=SEED,
                        key=entry["key"],
                        candidates=K.digest(dest / "candidates.npz"),
                        selection=K.digest(dest / "selection.json"),
                    )
                    np.savez_compressed(dest / "five.npz", **raw)
                    save(dest / "result.json", row)
                    print(oid, i + 1, "/24", row["status"], "safe", row["score"]["safe"], flush=True)
        finally:
            sc.scene.destroy()


def launch(oid):
    folder = ROOT / oid
    with (folder / "run.log").open("a") as log:
        return (
            subprocess.call(
                [sys.executable, "-u", "-m", __spec__.name, "worker", oid],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            == 0
        )


def summary(rows):
    cells = []
    for field in ("held", "safe", "damaged", "lost_hold"):
        count = sum(bool(r[field]) for r in rows)
        cells.append(f"{count}/{len(rows)} ({count/len(rows):.2%})")
    for field in ("peak_N", "sustained_N"):
        cells.append(f"{np.mean([r[field] for r in rows]):.2f}")
    return " | ".join(cells)


def report():
    meta = K.read(ROOT / "protocol.json")
    ids = targets()
    seen = set(K.read(data.SPLIT)["test_seen_in_hundred_a_train"])
    if len(seen) != 11 or not seen <= set(ids):
        raise ValueError("历史分组不符")
    # 已有对照只读，从保留的五指信号重算，不再执行。
    reference.load("ours")
    ours, baseline = {}, {}
    for oid in ids:
        entry = meta["inputs"][oid]
        base = K.read(five.ROOT / "ours" / oid / "score.json")
        if W.digest(base) != entry["reference"]:
            raise ValueError("冻结五指记录已变")
        ours[oid] = base["rows"]
        rows = [verify(oid, lay, entry) for lay in layout_inputs(oid, meta)]
        if any(r is None for r in rows):
            raise ValueError(f"{oid} 未完成全部 24 个摆放，不汇总部分成绩")
        baseline[oid] = rows
    lines = [
        "# bodex-E · XHand 39 件测试首抓",
        "",
        "同一批 936 个摆放，种子 8002，提起 50 mm 并保持两秒，软体按刚体仿真。只运行 BODex，冻结方法取已有五指复评。",
        "BODex 沿用 D 的网格和仿真位姿、右手三指、每次 100 个候选。GentleDexGrasp 使用带噪点云与原视觉先验。两者的几何输入不同。",
        "五指中任一指端连续三个 60 Hz 采样超过损伤阈值即判损。完整离台且持续有指端接触才算拿稳。保持期失效包括短时失联或碰支座，不等同掉落。各列可重叠。力为各回合五指最大值的平均，未执行按零计。",
        "",
        "| 分组 | 方法 | 拿稳 | 无损拿稳 | 损伤 | 保持期失效 | 峰值 N | 持续 N |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in [
        ("全部 39 件", ids),
        ("未参加早期训练 28 件", [o for o in ids if o not in seen]),
        ("参加过早期训练 11 件", [o for o in ids if o in seen]),
    ]:
        for method, records in [
            ("GentleDexGrasp", [r for o in group for r in ours[o]]),
            ("BODex", [r["score"] for o in group for r in baseline[o]]),
        ]:
            lines.append(f"| {name} | {method} | {summary(records)} |")
    all_rows = [r for o in ids for r in baseline[o]]
    counts = {s: sum(r["status"] == s for r in all_rows) for s in E.STATES}
    lines += [
        "",
        f"无解 {counts['no_plan']}，规划失败 {counts['motion']}，提前移动 {counts['moved']}，越界 {counts['redundant']}，完整执行 {counts['complete']}。全部计入分母，不重试。",
        "",
        "| 物体 | 本方法无损拿稳 | BODex 无损拿稳 | BODex 损伤 | BODex 保持期失效 | BODex 未完成动作 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    items = data.catalog()
    for o in ids:
        values = [sum(r["safe"] for r in ours[o])]
        values.extend(
            sum(r["score"][field] for r in baseline[o]) for field in ("safe", "damaged", "lost_hold")
        )
        values.append(sum(not r["score"]["valid"] for r in baseline[o]))
        lines.append(f"| {items[o]['name']} | " + " | ".join(f"{n}/24" for n in values) + " |")
    lines += ["", f"完整记录在 5090 的 `{ROOT}`。"]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[6:10]), flush=True)


def run(jobs):
    print(D.P.require_5090(), flush=True)
    os.environ["FRONTEND_HOLDOUT"] = "1"
    stamp = prepare()
    pending = []
    for oid in targets():
        if any(verify(oid, lay, stamp["inputs"][oid]) is None for lay in layout_inputs(oid, stamp)):
            pending.append(oid)
    if pending:
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        slots = jobs or max(1, min(5, int((free - 3) / 6.5)))
        print("核对 936 个摆放完成，待运行", len(pending), "件，并行", slots, "件", flush=True)
        failed = []
        with ThreadPoolExecutor(max_workers=slots) as queue:
            tasks = {queue.submit(launch, o): o for o in pending}
            for future in as_completed(tasks):
                oid = tasks[future]
                if not future.result():
                    failed.append(oid)
                    print(oid, "失败，见", ROOT / oid / "run.log", flush=True)
                else:
                    print(oid, "完成 24 次", flush=True)
        if failed:
            raise SystemExit(f"未完成的物体 {failed}，保留断点，不发布部分结果")
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "worker", "report"])
    parser.add_argument("oid", nargs="?", choices=targets())
    parser.add_argument("--jobs", type=int, choices=range(1, 9))
    args = parser.parse_args()
    if args.action == "worker" and args.oid:
        worker(args.oid)
    elif args.action == "report" and not args.oid:
        report()
    elif args.action == "run" and not args.oid:
        run(args.jobs)
    else:
        parser.error("仅按固定测试名单执行")
