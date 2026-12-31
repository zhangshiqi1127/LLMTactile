"""bodex-C · 三件物体，按 UltraDexGrasp 右手三指流程在 Genesis 中做九次首抓。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from risk_mvp import damage, scene
from risk_mvp.frontend import bodex_a as A, bodex_b as B, bodex_c_protocol as P, hundred_h_hold as monitor
from risk_mvp.frontend.bodex_a import K, X
from risk_mvp.frontend.gentle99_jobs import save

ROOT = Path("outputs/risk_mvp/bodex_C")
PLANNER = Path(__file__).with_name("bodex_c_planner.py")
ROBOT = Path("ur7e_xhand_sim/generated/ur7e_xhand.urdf").resolve()
OBJECTS = tuple(A.CASES)
STAGES = ("预抓", "进手", "收紧", "提起")
LABELS = dict(
    held="无损拿稳",
    broke="损伤",
    no_plan="无可用抓姿",
    motion="路径失败",
    moved="提前移动",
    redundant="越出运动范围",
    no_lift="未完整离台",
    lost="保持失败",
)


def setup():
    X.D.P.require_5090()
    if not X.DEFAULT_PYTHON.is_file():
        raise FileNotFoundError("缺失 A 已安装的 BODex 环境")
    if A.SEED != 7001 or A.LAYOUTS != 3 or len(OBJECTS) != 3:
        raise ValueError("仅允许原九个训练摆放")
    scene.build()
    scene.build_platform()
    P.fetch(ROOT / "upstream")
    wrist = P.prepare_arm(
        ROOT / "upstream", ROOT / "arm", ROBOT, A.SOURCE / A.HAND, X.backend.AXES, scene.ARM_JOINTS
    )
    files = [
        Path(__file__),
        Path(P.__file__),
        PLANNER,
        ROBOT,
        A.SOURCE / A.HAND,
        X.D.TABLE,
        Path(scene.__file__),
        Path(monitor.__file__),
        Path(damage.__file__),
    ]
    K.freeze(
        ROOT / "protocol.json",
        dict(
            ultra=P.ULTRA,
            solver=X.backend.REV,
            objects=list(OBJECTS),
            seed=A.SEED,
            n=A.LAYOUTS,
            candidates=P.COUNT,
            mode=P.HAND,
            arm=list(scene.ARM_JOINTS),
            hand=list(scene.HAND_JOINTS),
            height=scene.TABLE_TOP_Z,
            base_to_wrist=wrist.tolist(),
            lift_m=0.15,
            files={p.name: K.digest(p) for p in files},
        ),
    )


def layouts(oid, item):
    if oid not in OBJECTS:
        raise ValueError("仅限原三件")
    original = A.folder(oid).parent
    old = B.records(original, oid)
    if K.digest(X.D.mesh_path(X.D.OUT, oid)) != K.read(original / "protocol.json")["mesh"]:
        raise ValueError(f"{oid} 网格与 A 不符")
    lays = X.dataset98.layouts(X.H.layouts, {oid: item})(oid, A.LAYOUTS, A.SEED)
    for lay, r in zip(lays, old, strict=True):
        if (
            round(lay["yaw_deg"], 1) != r["yaw_deg"]
            or round(lay["mu"], 3) != r["mu"]
            or round(lay["mass_factor"], 3) != r["mass_factor"]
            or lay["threshold_N"] != r["attempts"][0]["threshold_N"]
        ):
            raise ValueError(f"{oid} 摆放或物性与 A 不符")
    return lays


def asset(folder, mesh):
    # 与上游相同的局部网格、质心、包围盒输入。物体坐标系为场景包围盒中心，单位米。
    for name in ("mesh", "info", "urdf"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    mesh.export(str(folder / "mesh/simplified.obj"), include_texture=False, include_color=False)
    save(
        folder / "info/simplified.json",
        dict(gravity_center=mesh.center_mass, obb=mesh.bounding_box_oriented.primitive.extents),
    )
    # 上游接口要求提供 URDF 路径。求解及预抓检查直接使用上述网格。
    (folder / "urdf/coacd.urdf").write_text(
        '<robot name="object"><link name="body"><visual><geometry><mesh filename="../mesh/simplified.obj" scale="1 1 1"/>'
        "</geometry></visual></link></robot>"
    )


@contextmanager
def planner(folder):
    # 两个 Python 环境分别加载 Genesis 和 cuRobo，不让 CUDA 扩展互相覆盖。
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    prefix = X.DEFAULT_PYTHON.absolute().parent.parent
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(prefix / "lib"), str(prefix / "targets/x86_64-linux/lib"), env.get("LD_LIBRARY_PATH", "")]
    )
    client, child = socket.socketpair()
    with client, child, client.makefile("rwb") as stream:
        proc = subprocess.Popen(
            [str(X.DEFAULT_PYTHON), "-u", str(PLANNER), str(folder), str(child.fileno())],
            pass_fds=(child.fileno(),),
            env=env,
        )
        child.close()

        def request(**message):
            stream.write((json.dumps(message, allow_nan=False) + "\n").encode())
            stream.flush()
            line = stream.readline()
            if not line:
                raise RuntimeError(f"规划进程退出，请查看 {folder}/run.log")
            return json.loads(line)

        try:
            yield request
        finally:
            if proc.poll() is None:
                client.shutdown(socket.SHUT_WR)
            if proc.wait() != 0:
                raise RuntimeError(f"规划进程失败，请查看 {folder}/run.log")


def object_pose(sc):
    center, rot = sc.object_pose()
    return np.r_[center[0], Rotation.from_matrix(rot[0]).as_quat()[[3, 0, 1, 2]]]


def hand_state(sc, wrist_to_base):
    pos, quat = sc.wrist_pose()
    ee = P.pose(P.matrix(np.r_[pos[0], quat[0]]) @ wrist_to_base)
    return dict(ee=ee.tolist(), q=sc.q()[0].tolist())


def moved(initial, current):
    delta = P.matrix(initial)[:3, :3].T @ P.matrix(current)[:3, :3]
    return (
        np.linalg.norm(current[:3] - initial[:3]) > 0.01
        or Rotation.from_matrix(delta).magnitude() > np.pi / 18
    )


def execute(sc, folder, lay, request, meta):
    idx = lay["layout"]
    sc.reset(center=np.array([sc.center0 + np.r_[lay["shift_xy"], 0.0]]), yaw=[lay["yaw_deg"]])
    sc.set_friction([lay["mu"]])
    sc.set_mass(np.array([lay["mass_factor"] * sc.mass_kg]))
    sc.set_gains()
    sc.step(sc.target, 10)
    initial = object_pose(sc)
    inverse = np.linalg.inv(meta["base_to_wrist"])
    home = hand_state(sc, inverse)
    selection = request(layout=idx, object_pose=initial.tolist(), **home)
    save(folder / str(idx) / "selection.json", selection)
    row = dict(
        object=folder.name,
        layout=idx,
        yaw_deg=lay["yaw_deg"],
        shift_xy=lay["shift_xy"],
        stats=selection["stats"],
        n_attempts=0,
        threshold_N=lay["threshold_N"],
        outcome="no_plan",
        lifted_10cm=False,
    )
    if selection["keys"] is None:
        return row
    fingers = X.L.FINGER_SETS["tripod"]["fingers"]
    judge = damage.DamageJudge(np.full((1, len(fingers)), lay["threshold_N"]))
    vertices = sc.info["mesh"].convex_hull.vertices
    trace = []

    def sample():
        return monitor.snapshot(sc, vertices, [0])[0]

    def tick(target):
        sc.step(target[None, :])
        contacts = sc.finger_contacts()
        fn = np.array([[contacts[f]["fn"][0] for f in fingers]])
        judge.update(fn, len(trace))
        trace.append(fn[0])

    def finish(status, stage):
        row.update(
            outcome="broke" if judge.broken[0] else status,
            stage=stage,
            damage_event=judge.event[0],
            force_N=trace,
        )
        return row

    paths = []
    row["paths"] = paths
    for stage in range(4):
        reply = request(stage=stage, **hand_state(sc, inverse))
        if "failure" in reply:
            row["reason"] = reply["failure"]
            return finish("motion", stage)
        actions = np.asarray(reply["targets"], float)
        if (
            actions.ndim != 2
            or actions.shape[1] != 18
            or len(actions) == 0
            or not np.isfinite(actions).all()
        ):
            raise ValueError("无效运动轨迹")
        paths.append(actions)
        row["n_attempts"] = 1
        for target in actions:
            # 20 Hz 位置指令，Genesis 60 Hz 同步读取接触及损伤。无手型增益或主动加力。
            for _ in range(3):
                tick(target)
            if stage < 2 and moved(initial, object_pose(sc)):
                return finish("moved", stage)
            ee = hand_state(sc, inverse)["ee"]
            # 上游机械臂基座相对本机绕 z 旋转 +90 度。按上游世界坐标判断后退。
            if -(ee[1] - home["ee"][1]) < -0.3 or ee[2] - home["ee"][2] > 0.15:
                return finish("redundant", stage)
        if stage == 2:
            close = sample()
    start = sample()
    row["rise_m"] = start["center_m"][2] - initial[2]
    row["lifted_10cm"] = bool(row["rise_m"] > 0.10)
    frames = []
    for _ in range(120):
        tick(actions[-1])
        frames.append(sample())
    check = monitor.summarize(close, start, frames)
    row["hold"] = check
    if check["held"]:
        return finish("held", 4)
    on_start = start["clearance_mm"] > 0 and not start["support"] and start["grip"]
    return finish("lost" if on_start else "no_lift", 4)


def worker(oid):
    X.D.P.require_5090()
    meta = K.read(ROOT / "protocol.json")
    folder = ROOT / oid
    item = X.D.catalog()[oid]
    generated = ROBOT.parent
    robot = (ROBOT, K.read(generated / "tactile_layout.json"))
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(generated / "platform.urdf", None)),
        X.dataset99.scene_assets(X.D.OUT, {oid: item}),
    ):
        lays = layouts(oid, item)
        sc = scene.GraspScene(oid, 1, backend="gpu")
        try:
            X.C.T.check_scene(sc, item["mu"])
            sc.home[6:] = P.HOME
            asset(folder, sc.info["mesh"])
            with planner(folder) as request:
                for lay in lays:
                    dest = folder / str(lay["layout"]) / "result.json"
                    if dest.exists():
                        continue
                    row = execute(sc, folder, lay, request, meta)
                    save(dest, row)
                    print(oid, lay["layout"], row["stats"], row["outcome"], flush=True)
        finally:
            sc.scene.destroy()


def results():
    rows = []
    for oid in OBJECTS:
        for idx in range(A.LAYOUTS):
            row = K.read(ROOT / oid / str(idx) / "result.json")
            if (
                row["object"] != oid
                or row["layout"] != idx
                or row["outcome"] not in LABELS
                or row["n_attempts"] not in (0, 1)
                or row["stats"]["valid"] > P.COUNT
                or (row["outcome"] == "held" and not row["hold"]["held"])
            ):
                raise ValueError("首抓记录不完整")
            rows.append(row)
    return rows


def report():
    rows = results()
    items = X.D.catalog()
    lifted = sum(r["lifted_10cm"] for r in rows)
    held = sum(r["outcome"] == "held" for r in rows)
    broke = sum(r["outcome"] == "broke" for r in rows)
    lines = [
        "# bodex-C · XHand 三物体验证",
        "",
        f"共 9 个摆放，提起末上升超过 100 mm 共 {lifted}/9，无损拿稳 {held}/9，损伤 {broke}/9。每个摆放最多一次首抓，无解及路径失败计入分母。",
        "固定右手三指，同一物体网格及仿真位姿，每个摆放生成 100 个候选。按初始腕姿距离选取。不按求解器通过标记筛选，不接入力控或额外手型增益。",
        "采用 Genesis 的 UR7e、触觉版 XHand、物理关节限位与默认驱动。抬升指令 150 mm。提起末按上游高度规则单列，不扣损伤。同一回合继续保持两秒，另统计完整离台且无损。与旧九次的判据不同。",
        "",
        "平台适配：机械臂位置限位取本机 UR7e 的 URDF，保留官方规划余量。固定基座未配置额外缩放时按原步长搜索，物体 URDF 显式使用单位缩放。未修改官方库。",
        "",
        "| 物体 | 摆放 | 有效候选 | 预抓可达 | 无碰撞 | 抓取可达 | 执行 | 抬高超过 100 mm | 结果 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        s = r["stats"]
        outcome = LABELS[r["outcome"]]
        if r["outcome"] == "motion":
            outcome = STAGES[r["stage"]] + "路径失败"
        lines.append(
            f"| {items[r['object']]['name']} | {r['layout']+1} | {s['valid']} | {s['pre_ik']} | {s['clear']} | {s['grasp_ik']} | {r['n_attempts']} | {int(r['lifted_10cm'])} | {outcome} |"
        )
    lines += ["", f"UltraDexGrasp `{P.ULTRA}`，BODex_api `{X.backend.REV}`。完整记录在 5090 的 `{ROOT}`。"]
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n")
    print(lines[2], flush=True)


def launch(oid):
    folder = ROOT / oid
    folder.mkdir(exist_ok=True)
    if all((folder / str(i) / "result.json").exists() for i in range(A.LAYOUTS)):
        return True
    with (folder / "run.log").open("a") as log:
        code = subprocess.call(
            [sys.executable, "-u", "-m", __spec__.name, "worker", oid], stdout=log, stderr=subprocess.STDOUT
        )
    print(oid, "完成" if not code else f"失败，见 {folder}/run.log", flush=True)
    return code == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "worker", "report"])
    parser.add_argument("oid", nargs="?", choices=OBJECTS)
    parser.add_argument("--jobs", type=int, choices=range(1, 4), default=3)
    args = parser.parse_args()
    if args.action == "worker" and args.oid:
        return worker(args.oid)
    if args.oid:
        parser.error("不允许单独指定实验对象")
    if args.action == "run":
        setup()
        with ThreadPoolExecutor(args.jobs) as pool:
            done = list(pool.map(launch, OBJECTS))
        if not all(done):
            raise SystemExit("未完成全部三件，保留已有记录")
    report()


if __name__ == "__main__":
    main()
