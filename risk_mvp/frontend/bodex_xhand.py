"""BODex_api 右手抓姿生成和 UR7e + XHand1 的 Genesis 首抓执行。

在项目根目录使用 .venv/bin/python -m risk_mvp.frontend.bodex_xhand --help。
BODex 的 pregrasp/grasp/squeeze 以关节位置执行，不输入 PoseCoder 或 ForceBelief。
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from risk_mvp import damage
from risk_mvp.frontend import api, censor_k as K, dataset98, dataset99, dataset100 as D, harness as H
from risk_mvp.frontend import (
    hundred_b as B,
    hundred_c as C,
    slip_reflex as S,
    bodex_backend as backend,
    bodex_filter,
    pose_select as PS,
)
from risk_mvp.grasp import episode as GE, library as L
from ur7e_xhand_sim.build_assets import HAND_JOINTS

URDF = Path("ur7e_xhand_sim/sources/xhand/urdf/xhand_right.urdf")
OUT = Path("outputs/risk_mvp/bodex_xhand")
DEFAULT_PYTHON = Path("outputs/bodex/env/bin/python")


def ranked_plans(poses, success, grasp_error, dist_error, mode):
    """先排内部检查通过的候选，再按最大受力误差排序。此处不决定执行哪个。"""
    ranked = []
    for i, (pair, ok, err, dist) in enumerate(zip(poses, success, grasp_error, dist_error, strict=True)):
        if not (np.isfinite(pair).all() and np.isfinite(err).all() and np.isfinite(dist).all()):
            continue
        if np.any(np.linalg.norm(pair[:, :3], axis=1) > api.MAX_OFFSET_M) or np.any(
            np.linalg.norm(pair[:, 3:7], axis=1) < 1e-8
        ):
            continue
        angles = pair[:, 7:]
        if np.any(angles < api.HAND_LOWER - api.HAND_TOL_RAD) or np.any(
            angles > api.HAND_UPPER + api.HAND_TOL_RAD
        ):
            continue
        ranked.append((not bool(ok), float(np.max(err)), float(np.max(dist)), i))
    for failed, err, dist, i in sorted(ranked):
        pre, grasp = poses[i].copy()
        pre[7:] = np.clip(pre[7:], api.HAND_LOWER, api.HAND_UPPER)
        grasp[7:] = np.clip(grasp[7:], api.HAND_LOWER, api.HAND_UPPER)
        # 与 UltraDexGrasp 的右手单臂接口一致，收紧阶段延续合拢角度增量。
        squeeze = np.clip(2 * grasp[7:] - pre[7:], api.HAND_LOWER, api.HAND_UPPER)
        yield dict(
            mode=mode,
            index=i,
            converged=not failed,
            grasp_error=err,
            dist_error=dist,
            pre=pre.tolist(),
            grasp=grasp.tolist(),
            squeeze=squeeze.tolist(),
        )


def plan(observations, folder, mode, seed, python, *, sc, cached_only=False):
    cache = folder.parent
    points = np.stack([obs["points"] for obs in observations])
    settings = dict(mode=mode, seed=seed, joints=list(HAND_JOINTS), urdf=str(URDF.resolve()))
    stamp = dict(
        backend=backend.REV,
        script=K.digest(backend.__file__),
        mode=mode,
        seed=seed,
        urdf=K.digest(URDF),
        points=hashlib.sha256(points.tobytes()).hexdigest(),
    )
    inputs = cache / "inputs.json"
    result = cache / "candidates.npz"
    if result.exists():
        if K.read(inputs) != stamp:
            raise ValueError(f"{inputs} 的输入已变化，不能混用候选")
    elif cached_only:
        raise FileNotFoundError(f"缺少已有候选 {result}，停止，不重新求解")
    else:
        K.freeze(inputs, stamp)
        request = cache / "clouds.npz"
        np.savez(request, points=points, settings=json.dumps(settings))
        # 求解器与 Genesis 使用不同的 CUDA 扩展，避免继承项目 Python 搜索路径。
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
        prefix = Path(python).absolute().parent.parent
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(prefix / "lib"), str(prefix / "targets/x86_64-linux/lib"), env.get("LD_LIBRARY_PATH", "")]
        ).rstrip(os.pathsep)
        subprocess.run(
            [str(python), backend.__file__, str(request.resolve()), str(result.resolve())],
            check=True,
            env=env,
        )
    with np.load(result, allow_pickle=False) as z:
        if z["revision"].item() != backend.REV or z["poses"].shape[0] != len(points):
            raise ValueError("候选版本或摆放数量不一致")
        rankings = [
            ranked_plans(*args, mode)
            for args in zip(z["poses"], z["success"], z["grasp_error"], z["dist_error"], strict=True)
        ]
    plans, rejected = bodex_filter.choose(sc, observations, rankings)
    K.save(folder / "rejected.json", rejected)
    K.save(folder / "plans.json", plans)
    return plans


def first_loss(has, fingers, close, lift):
    for j, f in enumerate(fingers):
        if not has[close - 1, j]:
            return f, "lost during close" if has[:close, j].any() else "never touched"
    lost = np.argwhere(~has[close:])
    if len(lost):
        t, j = lost[0]
        return fingers[j], "lost during lift" if t < lift else "lost during hold"
    return None, None


def tracking(sc, position, quat):
    """实际到位与名义腕姿的偏差，包含 IK、控制跟踪和接触造成的偏移。"""
    p, q = sc.wrist_pose()
    return np.linalg.norm(p - position, axis=1) * 1000, [
        PS.rot_deg(a, b) for a, b in zip(q, quat, strict=True)
    ]


def execute(runner, observations, plans, mode):
    """已有场景、噪声、阈值、分段提起与判定。只用 BODex 的腕姿和手部关节目标。"""
    live = [i for i, p in enumerate(plans) if p is not None]
    if not live:
        return {}
    sc = runner.sc
    fingers = L.FINGER_SETS[mode]["fingers"]
    # 批环境保持原始编号。无解行保持空手静止，不把占位姿态计作抓取。
    valid = np.array([p is not None for p in plans])
    batch = [p or plans[live[0]] for p in plans]
    pre = np.array([p["pre"] for p in batch])
    grasp = np.array([p["grasp"] for p in batch])
    squeeze = np.array([p["squeeze"] for p in batch])
    center = np.stack([o["center"] for o in observations])
    lays = runner.lays
    sc.reset(center=runner.centers, yaw=[r["yaw_deg"] for r in lays])
    sc.set_friction([r["mu"] for r in lays])
    sc.set_mass(np.array([r["mass_factor"] for r in lays]) * sc.mass_kg)
    sc.set_gains()
    ticks = GE.PHASE_TICKS
    sc.step(sc.target, ticks["settle"])
    judge = damage.DamageJudge(
        np.repeat(np.array([r["threshold_N"] for r in lays])[:, None], len(fingers), axis=1)
    )
    force, contacts = [], []

    def move(arm, hand, count, *, record=False, profile=None):
        start = sc.target.copy()
        goal = np.concatenate((arm, hand), axis=1)
        goal[~valid] = start[~valid]
        for i in range(1, count + 1):
            if record:
                c = sc.finger_contacts()
                fn = np.stack([c[f]["fn"] for f in fingers], axis=1)
                judge.update(fn, len(force))
                force.append(fn)
                contacts.append(np.stack([c[f]["has"] for f in fingers], axis=1))
            u = i / count
            blend = profile(i) if profile else u * u * (3 - 2 * u)
            sc.step(start + blend * (goal - start))

    wrist = center + pre[:, :3]
    q_pre, e_pre = sc.ik(wrist + api.APPROACH_DEFAULT, pre[:, 3:7])
    move(q_pre, pre[:, 7:], ticks["approach"])
    q_align, e_align = sc.ik(wrist, pre[:, 3:7])
    move(q_align, pre[:, 7:], ticks["descend"])
    sc.step(sc.target, 10)
    sag = wrist - sc.wrist_pose()[0]
    move(sc.ik(wrist + sag, pre[:, 3:7])[0], pre[:, 7:], ticks["correct"] - 10)
    pre_mm, pre_deg = tracking(sc, wrist, pre[:, 3:7])
    c = sc.finger_contacts()
    early = np.any([c[f]["has"] for f in GE.ALL_FINGERS], axis=0) | (c["other_robot_obj_N"] > 0.05)
    table = c["table_robot_N"].copy()
    sc.set_gains(finger_gain=float(L.template(mode).get("grip_gain", 1.0)), fingers=fingers)
    target = center + grasp[:, :3] + sag
    q_grasp, e_grasp = sc.ik(target, grasp[:, 3:7])
    close = ticks["close"]
    move(q_grasp, grasp[:, 7:], close // 2, record=True)
    grasp_mm, grasp_deg = tracking(sc, center + grasp[:, :3], grasp[:, 3:7])
    move(q_grasp, squeeze, close - close // 2, record=True)
    before = sc.object_pose()[0].copy()
    lift = sum(S.LIFT_STAGES)
    q_lift, _ = sc.ik(target + bodex_filter.LIFT, grasp[:, 3:7])
    move(q_lift, squeeze, lift, record=True, profile=S.lift_profile)
    move(q_lift, squeeze, ticks["hold"], record=True)
    height = sc.object_pose()[0][:, 2] - before[:, 2]
    has = np.stack(contacts)
    normal = np.stack(force)
    held = has[-ticks["hold"] :].mean(0)
    mean_fn = normal[-ticks["hold"] :].mean(0)
    rows = {}
    for i in live:
        row = dict(
            pre_wrist_mm=float(pre_mm[i]),
            pre_wrist_deg=float(pre_deg[i]),
            grasp_wrist_mm=float(grasp_mm[i]),
            grasp_wrist_deg=float(grasp_deg[i]),
            close_contacts=[f for f, v in zip(fingers, has[close - 1, i]) if v],
            pre_touch=bool(early[i]),
            lift_m=float(height[i]),
            table_N_before_close=float(table[i]),
            ik_err_pre=float(np.linalg.norm(e_pre[i, :3])),
            ik_err_align=float(max(np.linalg.norm(e_align[i, :3]), np.linalg.norm(e_grasp[i, :3]))),
            first_loss=first_loss(has[:, i], fingers, close, lift),
            hold_contact_frac=dict(zip(fingers, held[i].tolist())),
            hold_normal_N=dict(zip(fingers, mean_fn[i].tolist())),
            max_finger_N=dict(zip(fingers, judge.max_sustained[i].tolist())),
            threshold_N=float(lays[i]["threshold_N"]),
            broke=bool(judge.broken[i]),
            damage_event=judge.event[i],
        )
        row["success"] = L.held(row)
        row["outcome"] = H.outcome_of(row)
        rows[i] = row
    return rows


def records(oid, lays, plans, rows):
    result = []
    for i, (lay, p) in enumerate(zip(lays, plans, strict=True)):
        info = rows[i] if p is not None else dict(outcome="no_plan")
        outcome = info["outcome"]
        result.append(
            dict(
                object=oid,
                layout=lay["layout"],
                yaw_deg=round(lay["yaw_deg"], 1),
                mu=round(lay["mu"], 3),
                mass_factor=round(lay["mass_factor"], 3),
                first=outcome,
                final=outcome,
                held=outcome == "held",
                n_attempts=int(p is not None),
                attempts=[] if p is None else [dict(attempt=0, plan=p, **info)],
            )
        )
    return result


def result_folder(oid, mode, seed, layouts):
    parent = OUT / mode / oid / f"{seed}_{layouts}"
    if oid in dataset98.CENTERED:
        parent = parent / "centered"
    return parent / "screened"


def run(args, *, verify_poses=None, cached_only=False):
    D.P.require_5090()
    items = D.catalog()
    oid = args.object
    group = next(s for s, ids in dataset99.split().items() if oid in ids)
    if group == "test" and os.getenv("FRONTEND_HOLDOUT") != "1":
        raise SystemExit("留出物体需显式设置 FRONTEND_HOLDOUT=1")
    seed = B.A.SEEDS[group]
    folder = result_folder(oid, args.mode, seed, args.layouts)
    if cached_only and not (folder.parent / "candidates.npz").is_file():
        raise FileNotFoundError(f"{folder.parent} 未找到已有候选，不重复求解")
    folder.mkdir(parents=True, exist_ok=True)
    mesh = D.mesh_path(D.OUT, oid)
    protocol = dict(
        object=oid,
        seed=seed,
        layouts=args.layouts,
        mode=args.mode,
        mesh=K.digest(mesh),
        table=K.digest(D.TABLE),
        split=group,
        split_sha256=K.digest(dataset99.SPLIT),
        script=K.digest(__file__),
        selection=K.digest(bodex_filter.__file__),
        geometry=K.digest(bodex_filter.kin.__file__),
        scene=K.digest(D.__file__),
        backend=K.digest(backend.__file__),
        revision=backend.REV,
        support_m=dataset99.SUPPORTS.get(oid, D.phone15.SUPPORTS.get(oid)),
        hand_mu=D.HAND_MU,
        angular=False,
    )
    dest = folder / "results.json"
    stamp = folder / "protocol.json"
    if oid in dataset98.CENTERED:
        protocol.update(placement="centered", layout_code=K.digest(dataset98.__file__))
    elif dest.is_file() and stamp.is_file():
        # 只有三件薄片的摆放改变。原脚本生成的其它完整记录仍可按原协议读取。
        original = "125843e872d59b09721b20044378eada862926c93860154d90da848ac0c370e5"
        if K.read(stamp) == dict(protocol, script=original):
            print("复用", dest, K.read(dest)["summary"])
            return
    K.freeze(stamp, protocol)
    if dest.exists():
        print("复用", dest, K.read(dest)["summary"])
        return
    with dataset99.scene_assets(D.OUT, {oid: items[oid]}):
        lays = dataset98.layouts(H.layouts, items)(oid, args.layouts, seed)
        runner = H.SimRunner(oid, lays, backend="gpu", hold="plan", damage=True)
        try:
            C.T.check_scene(runner.sc, items[oid]["mu"])
            if oid in dataset99.SUPPORTS:
                C.check_cookie(runner.sc)
            obs = H.first_observations(oid, lays, runner, seed)
            runner.sc.reset(center=runner.centers, yaw=[r["yaw_deg"] for r in lays])
            plans = plan(obs, folder, args.mode, seed, args.bodex_python, sc=runner.sc, cached_only=cached_only)
            if verify_poses is not None:
                verify_poses(folder, plans)
            rows = execute(runner, obs, plans, args.mode)
            rec = records(oid, lays, plans, rows)
        finally:
            runner.sc.scene.destroy()
    counts = Counter(r["first"] for r in rec)
    summary = dict(
        n=len(rec),
        held=counts["held"],
        held_pct=100 * counts["held"] / len(rec),
        crushed=counts["broke"],
        no_plan=counts["no_plan"],
        outcomes=dict(counts),
        converged=sum(bool(p and p["converged"]) for p in plans),
    )
    K.save(dest, dict(split=group, seed=seed, method="BODex_api XHand1", records=rec, summary=summary))
    print(dest, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", required=True, choices=sum(dataset99.split().values(), []))
    parser.add_argument("--mode", choices=backend.MODES, default="tripod")
    parser.add_argument("--layouts", type=int, choices=range(1, 25), default=1)
    parser.add_argument("--bodex-python", type=Path, default=DEFAULT_PYTHON)
    run(parser.parse_args())
