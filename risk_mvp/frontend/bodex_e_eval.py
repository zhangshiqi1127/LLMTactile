"""只更换正式评测的摆放、提起任务和独立判分。抓取位置控制沿用 bodex-D。"""
import numpy as np

from risk_mvp.baselines import lift_trace
from risk_mvp.baselines.robustdexgrasp import protocol as five
from risk_mvp.frontend import bodex_c as C, slip_reflex
from risk_mvp.frontend.gentle99_jobs import save
from risk_mvp.grasp.library import yaw_mat

LIFT_M = 0.05
LIFT_TICKS = sum(slip_reflex.LIFT_STAGES)
HOLD_TICKS = 120
STATES = ("complete", "no_plan", "motion", "moved", "redundant")


def reset(sc, lay):
    center = sc.center0 + np.r_[lay["shift_xy"], 0.0]
    degrees = lay["yaw_deg"]
    sc.reset(center=center[None, :], yaw=np.deg2rad([degrees]))
    actual, rot = sc.object_pose()
    if not np.allclose(actual[0], center, rtol=0, atol=1e-5) or not np.allclose(
        rot[0], yaw_mat(degrees), rtol=0, atol=1e-5
    ):
        raise ValueError("重置后的物体位置或旋转与原摆放不符")
    sc.set_friction([lay["mu"]])
    sc.set_mass(np.array([lay["mass_factor"] * sc.mass_kg]))
    sc.set_gains()
    sc.step(sc.target, 10)


def lift_commands(start, path):
    """保留 D 的提起路径和收紧角度。按统一的 30/30/60 帧时间曲线采样。"""
    knots = np.vstack((start[:6], path[:, :6]))
    t = np.array([slip_reflex.lift_profile(i) for i in range(1, LIFT_TICKS + 1)]) * len(path)
    arm = np.stack([np.interp(t, np.arange(len(knots)), col) for col in knots.T], axis=1)
    return np.column_stack([arm, np.tile(path[-1, 6:], (LIFT_TICKS, 1))])


def score(row, lay, forces, gap, support):
    """未到保持阶段的首抓也占分母，记录中断前五指是否已经造成损伤。"""
    steps = row["steps"]
    if (
        row["status"] not in STATES
        or row["layout"] != lay["layout"]
        or forces.shape != (steps, 5)
        or not np.isfinite(forces).all()
        or row["n_attempts"] != int(steps > 0)
        or steps != sum(row["stage_ticks"])
    ):
        raise ValueError("首抓记录或五指采样不完整")
    limit = lay["threshold_N"]
    if row["status"] == "complete":
        if (
            row["stage_ticks"][-2:] != [LIFT_TICKS, HOLD_TICKS]
            or not all(row["stage_ticks"][:3])
            or gap.shape != (121,)
            or support.shape != (121,)
        ):
            raise ValueError("提起和保持必须连续记录")
        item = five.summarize(
            forces[:, None, :], [limit], gap[:, None], support[:, None], np.array([True])
        )[0]
        return dict(item, layout=lay["layout"])
    if len(gap) != len(support) or len(gap) > 1 or row["stage_ticks"][-1]:
        raise ValueError("中断记录中不应有保持阶段")
    f = forces.astype(float)
    sustained = float(np.minimum(np.minimum(f[2:], f[1:-1]), f[:-2]).max(initial=0))
    return dict(
        layout=lay["layout"],
        valid=False,
        held=False,
        safe=False,
        lost_hold=False,
        damaged=bool(sustained > limit),
        threshold_N=limit,
        sustained_N=sustained,
        peak_N=float(f.max(initial=0)),
        min_gap_mm=None,
        ticks=steps,
    )


def execute(sc, folder, lay, request, meta):
    reset(sc, lay)
    rec = five.Recorder(sc, [lay])
    trace = lift_trace.LiftTrace(rec)
    initial = C.object_pose(sc)
    inverse = np.linalg.inv(meta["base_to_wrist"])
    home = C.hand_state(sc, inverse)
    idx = lay["layout"]
    dest = folder / str(idx)
    selection = request(layout=idx, object_pose=initial.tolist(), **home)
    save(dest / "selection.json", selection)
    row = dict(
        layout=idx,
        object=folder.name,
        status="no_plan",
        stats=selection["stats"],
        initial=initial.tolist(),
        stage_ticks=[0] * 5,
        paths=[],
    )

    def finish(status, stage, reason=None):
        row.update(
            status=status,
            stage=stage,
            reason=reason,
            steps=len(rec.forces),
            n_attempts=int(bool(rec.forces)),
        )
        raw = dict(
            forces=np.asarray(rec.forces).reshape(-1, 5),
            gap=np.asarray(rec.gap).reshape(-1),
            support=np.asarray(rec.support, bool).reshape(-1),
        )
        row["score"] = score(row, lay, **raw)
        lift_trace.save(dest, trace.rows([0], [idx]))
        return row, raw

    if selection["keys"] is None:
        return finish("no_plan", 0)
    for stage in range(4):
        reply = request(stage=stage, **C.hand_state(sc, inverse))
        if "failure" in reply:
            return finish("motion", stage, reply["failure"])
        path = np.asarray(reply["targets"], float)
        if path.ndim != 2 or path.shape[1] != 18 or not len(path) or not np.isfinite(path).all():
            raise ValueError("规划器返回无效指令，停止而非记作抓取失败")
        row["paths"].append(path)
        if stage == 3:
            path = lift_commands(sc.target[0], path)
        # 保留 D 的 20 Hz 进手、收紧指令。五指只读监测自接近开始，每秒 60 次。
        for j, target in enumerate(path):
            for _ in range(1 if stage == 3 else 3):
                sc.step(target[None, :])
                row["stage_ticks"][stage] += 1
                if stage == 3:
                    trace.tick(j + 1 == len(path))
                else:
                    rec.sample(False)
            if stage < 2 and C.moved(initial, C.object_pose(sc)):
                return finish("moved", stage)
            if stage < 3 or (j + 1) % 3 == 0:
                ee = C.hand_state(sc, inverse)["ee"]
                if -(ee[1] - home["ee"][1]) < -0.3 or ee[2] - home["ee"][2] > 0.15:
                    return finish("redundant", stage)
    # 提起的最后一个采样同时是保持的起点。没有额外物理步，也不重复记录受力。
    for _ in range(HOLD_TICKS):
        sc.step(path[-1][None, :])
        row["stage_ticks"][4] += 1
        rec.sample(True)
    return finish("complete", 4)
