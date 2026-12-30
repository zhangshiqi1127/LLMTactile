"""bodex-A：三个训练物体，复用同一批候选检查坐标与位置控制首抓。"""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from risk_mvp.frontend import bodex_xhand as X, kin, censor_k as K

OUT = Path("outputs/risk_mvp/bodex_A")
CASES = {"ph_apple": "tripod", "ph_coffee_box": "tripod", "h_glue_stick": "pinch"}
LAYOUTS = 3
SEED = X.B.A.SEEDS["train"]
SOURCE = Path("outputs/bodex/BODex_api")
HAND = Path("src/bodex/content/assets/robot/xhand/xhand_right.urdf")


def folder(oid):
    return X.result_folder(oid, CASES[oid], SEED, LAYOUTS)


def pose_matrix(pose):
    return kin.tf(kin.quat_mat(pose[3:7]), pose[:3])


def residual(source, local, raw, converted, fingers):
    """两条运动学链分别从原始虚拟基座和已转换的腕姿计算末节坐标。"""
    base = pose_matrix(raw) @ source.joints[kin.ROOT_LINK]["T"]
    wrist = pose_matrix(converted)
    left = source.fk(raw[7:])
    right = local.fk(converted[7:])
    axes = kin.tf(X.backend.AXES.T, np.zeros(3))
    mm, deg = [], []
    for link in [kin.ROOT_LINK, *[kin.DISTAL[f] for f in fingers]]:
        a = base @ left[link] @ axes
        b = wrist @ right[link]
        mm.append(float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000))
        deg.append(float(np.rad2deg(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())))
    return max(mm), max(deg)


def verify_poses(path, plans):
    source = kin.HandModel(SOURCE / HAND)
    local = kin.HandModel(X.URDF)
    checks = []
    with np.load(path.parent / "candidates.npz", allow_pickle=False) as z:
        solutions = z["solution"]
        for i, plan in enumerate(plans):
            if plan is None:
                continue
            fingers = X.L.FINGER_SETS[plan["mode"]]["fingers"]
            for j, phase in enumerate(("pre", "grasp")):
                raw = solutions[i, plan["index"], j]
                mm, deg = residual(source, local, raw, np.array(plan[phase]), fingers)
                checks.append(dict(layout=i, phase=phase, mm=mm, deg=deg))
    K.save(path / "frames.json", checks)
    # 只检查坐标变换的数值一致性，不能据此断言机器人已到位。
    if any(not (v["mm"] <= 0.5 and v["deg"] <= 0.1) for v in checks):
        raise ValueError(f"{path} 两套手模型坐标未对齐，停止此物体执行")


def worker(oid):
    from risk_mvp import scene

    generated = Path("ur7e_xhand_sim/generated").resolve()
    robot = (generated / "ur7e_xhand.urdf", K.read(generated / "tactile_layout.json"))
    args = SimpleNamespace(object=oid, mode=CASES[oid], layouts=LAYOUTS, bodex_python=X.DEFAULT_PYTHON)
    # 主进程生成一次，三个场景只读，避免并发覆盖机械手与桌面。
    with patch.object(scene, "build", return_value=robot), patch.object(
        scene, "build_platform", return_value=(generated / "platform.urdf", None)
    ):
        X.run(args, verify_poses=verify_poses, cached_only=True)


def report():
    items = X.D.catalog()
    lines = [
        "# bodex-A · XHand1 选姿检查",
        "",
        "训练物体，每件 3 个摆放，每个摆放最多一次抓取。只使用 BODex 关节位置控制，未接入 ForceBelief。",
        "转换误差为两份 URDF 的腕部和参与抓取的指末节坐标最大偏差。到位误差为仿真手腕相对目标的中位偏差。",
        "",
        "| 物体 | 手型 | 内部通过 | 执行 | 合拢全接触 | 拿稳 | 压坏 | 转换 mm / ° | 预抓到位 mm / ° | 抓取到位 mm / ° |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    details = []
    total = Counter()
    for oid, mode in CASES.items():
        path = folder(oid)
        rec = K.read(path / "results.json")["records"]
        if [(r["object"], r["layout"]) for r in rec] != [(oid, i) for i in range(LAYOUTS)]:
            raise ValueError(f"{oid} 首抓记录不齐")
        attempted = [r["attempts"][0] for r in rec if r["attempts"]]
        checks = K.read(path / "frames.json")
        expected = [(r["layout"], phase) for r in rec if r["attempts"] for phase in ("pre", "grasp")]
        if [(v["layout"], v["phase"]) for v in checks] != expected:
            raise ValueError("坐标核验记录不齐")
        counts = Counter(r["first"] for r in rec)
        total.update(counts)
        converged = sum(t["plan"]["converged"] for t in attempted)
        contact = sum(len(t["close_contacts"]) == len(X.L.FINGER_SETS[mode]["fingers"]) for t in attempted)
        geom = (
            "—"
            if not checks
            else f"{max(v['mm'] for v in checks):.4f} / {max(v['deg'] for v in checks):.4f}"
        )

        def actual(phase):
            if not attempted:
                return "—"
            return " / ".join(
                f"{np.median([t[phase+'_wrist_'+key] for t in attempted]):.2f}" for key in ("mm", "deg")
            )

        name = items[oid]["name"]
        lines.append(
            f"| {name} | {'三指' if mode=='tripod' else '两指'} | {converged} | {len(attempted)} | {contact} | "
            f"{counts['held']} | {counts['broke']} | {geom} | {actual('pre')} | {actual('grasp')} |"
        )
        details.append(f"- {name}　" + "、".join(f"{k} × {n}" for k, n in counts.items()))
    n = sum(total.values())
    lines[2:2] = [
        f"拿稳 {total['held']}/{n}，压坏 {total['broke']}，无有效抓姿 {total['no_plan']}。仅作接口检查，不代表整体成功率。",
        "",
    ]
    lines.extend(
        [
            "",
            *details,
            "",
            "内部通过指所选抓姿通过 BODex 内部检查。按原排名排查碰桌、提前触物和机械臂可达性，均不通过计入失败。",
            f"复用 5090 的 `{X.OUT}` 原候选，新结果和排除原因在各自的 `screened/` 子目录。",
        ]
    )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def run_workers(out, jobs):
    """共用只读候选的执行入口，各任务分别写日志和摘要。"""
    from risk_mvp import scene

    out.mkdir(parents=True, exist_ok=True)
    generated = Path("ur7e_xhand_sim/generated")
    if not all((generated / key).is_file() for key in ("ur7e_xhand.urdf", "tactile_layout.json")):
        scene.build()
    if not (generated / "platform.urdf").is_file():
        scene.build_platform()
    failed = []
    for start in range(0, len(CASES), jobs):
        batch = {}
        for oid in list(CASES)[start : start + jobs]:
            with (out / f"{oid}.log").open("a") as log:
                batch[oid] = subprocess.Popen(
                    [sys.executable, "-u", "-m", "risk_mvp.frontend.bodex_a", "worker", oid],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        failed.extend(oid for oid, proc in batch.items() if proc.wait())
    if failed:
        raise SystemExit(f"未完成 {failed}，详见对应物体日志。已完成的首抓保留。")


def run(jobs=3):
    run_workers(OUT, jobs)
    report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["run", "worker", "report"])
    parser.add_argument("object", choices=list(CASES), nargs="?")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if not set(CASES) <= set(X.dataset99.split()["train"]):
        raise ValueError("仅允许使用当前训练物体")
    if args.cmd == "report":
        report()
        return
    X.D.P.require_5090()
    if args.cmd == "run":
        run(args.jobs)
    elif args.object:
        worker(args.object)
    else:
        parser.error("缺少物体编号")


if __name__ == "__main__":
    main()
