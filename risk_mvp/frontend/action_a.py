"""action-A。Astra 每个摆放只预测一条动作序列，在 5090 仿真中全程执行位置目标。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from risk_mvp import astra_model, damage, scene
from risk_mvp.frontend import (
    astra_action as action,
    action_inputs,
    dataset98 as data,
    dataset100 as D,
    friction_b as V,
    harness as H,
    hundred_h_hold as monitor,
    hundred_c,
    hundred_e_jobs as W,
    hundred_k_jobs as supports,
    contact_b,
    pose_select,
    slip_reflex,
)
from risk_mvp.frontend.censor_k import digest, freeze, read
from risk_mvp.frontend.gentle99_jobs import save
from ur7e_xhand_sim.build_assets import FINGERS

LEGACY = Path("outputs/risk_mvp/action_A")
ROOT = LEGACY / "inputs_v2"
CASES = ("ph_apple", "ph_coffee_box", "h_glue_stick")
SEED, N = 7001, 3
TICKS = (120, 60, 60, 60)
LIFT_M, HOLD_TICKS = 0.05, 120
ASSETS = Path("ur7e_xhand_sim/generated")
LABEL = dict(invalid="动作无效", ik="腕位不可达", held="无损拿稳", broke="损伤", lost="保持失败", no_lift="提起末未拿稳")


def request_key(prompt, photo_digest):
    return W.digest([prompt, photo_digest, astra_model.MODEL, astra_model.EFFORT, action.SCHEMA])


def request(folder, index, obs, item, image, flags, *, expected=None):
    """只给模型共享的抓取前输入。无效的原始回答也缓存，不重问。"""
    prompt = action.prompt(obs, item)
    key = request_key(prompt, digest(image))
    if expected is not None and key != expected:
        raise ValueError("核对后输入发生变化")
    path = folder / f"reply_{index}.json"
    if not path.exists():
        raw = V.S.ask_json(
            "codex",
            flags,
            image,
            prompt,
            action.SCHEMA,
            astra_model.MODEL,
            astra_model.EFFORT,
            600,
            log=folder / f"model_{index}.log",
        )
        save(path, dict(key=key, reply=raw))
    answer = read(path)
    if answer["key"] != key:
        raise ValueError(f"{path} 与当前输入不符")
    try:
        return action.decode(json.loads(answer["reply"])), None
    except (ValueError, OverflowError) as exc:
        return None, str(exc)


def drive(sc, lays, centers, observed, decisions, sample):
    """按四帧目标执行一次。观察器只记录，返回值不用于控制。"""
    rows = [
        dict(layout=i, error=error, outcome="invalid" if error else None, frames=[], steps=0)
        for i, (_, error) in enumerate(decisions)
    ]
    live = np.array([a is not None for a, _ in decisions])
    if not live.any():
        return rows
    angles = [lay["yaw_deg"] for lay in lays]
    sc.reset(center=centers, yaw=np.deg2rad(angles))
    actual, rotations = sc.object_pose()
    expected = np.stack([H.L.yaw_mat(deg) for deg in angles])
    if not np.allclose(actual, centers, atol=1e-5, rtol=0) or not np.allclose(
        rotations, expected, atol=1e-5, rtol=0
    ):
        raise ValueError("仿真重置位置或朝向与点云摆放不符")
    sc.set_friction([lay["mu"] for lay in lays])
    sc.set_mass(np.array([lay["mass_factor"] for lay in lays]) * sc.mass_kg)
    sc.set_gains()
    sc.step(sc.target, 10)
    # 空行仅为保持批大小，目标始终锁在原位置。
    first = decisions[np.flatnonzero(live)[0]][0]
    keys = np.stack([a if a is not None else first for a, _ in decisions])

    def move(goal, steps, phase):
        lifting = phase == "lift"
        start = sc.target.copy()
        goal[~live] = start[~live]
        for t in range(1, steps + 1):
            u = t / steps
            ratio = slip_reflex.lift_profile(t) if lifting else u * u * (3 - 2 * u)
            sc.step(start + ratio * (goal - start))
            sample(phase, t == steps, live)

    for j, (phase, steps) in enumerate(
        zip((*action.PHASES, "lift"), (*TICKS, sum(slip_reflex.LIFT_STAGES)), strict=True)
    ):
        if not live.any():
            break
        key = keys[:, min(j, len(action.PHASES) - 1)]
        lifting = phase == "lift"
        pos = observed + key[:, :3]
        if lifting:
            pos[:, 2] += LIFT_M
        quat = key[:, 3:7]
        q, err = sc.ik(pos, quat)
        pos_err = np.linalg.norm(err[:, :3], axis=1)
        rot_err = np.linalg.norm(err[:, 3:], axis=1)
        reachable = np.isfinite(q).all(1) & (pos_err <= 0.0005) & (rot_err <= 0.005)
        for i in np.flatnonzero(live & ~reachable):
            rows[i].update(outcome="ik", error=phase)
        live &= reachable
        if not live.any():
            break
        move(np.concatenate([q, key[:, 7:]], axis=1), steps, phase)
        wrist, rotation = sc.wrist_pose()
        actual = sc.q()
        for i in np.flatnonzero(live):
            rows[i]["steps"] += steps
            rows[i]["frames"].append(
                dict(
                    phase=phase,
                    target=key[i].tolist(),
                    world_m=pos[i].tolist(),
                    arm_target_rad=q[i].tolist(),
                    actual_joints=actual[i].tolist(),
                    wrist_mm=float(np.linalg.norm(wrist[i] - pos[i]) * 1000),
                    wrist_deg=pose_select.rot_deg(rotation[i], quat[i]),
                    hand_rad=float(np.mean(np.abs(actual[i, 6:] - key[i, 7:]))),
                )
            )
    if live.any():
        for _ in range(HOLD_TICKS):
            move(sc.target.copy(), 1, "hold")
        for i in np.flatnonzero(live):
            rows[i]["steps"] += HOLD_TICKS
    return rows


def execute(sc, lays, centers, observed, decisions):
    """保留 action-A 的诊断和统计方式。"""
    sc.finger_link = {f: sc.robot.get_link(name) for f, name in FINGERS.items()}
    thresholds = np.array([lay["threshold_N"] for lay in lays])
    judge = damage.DamageJudge(np.repeat(thresholds[:, None], len(FINGERS), axis=1))
    vertices = np.asarray(sc.info["mesh"].vertices)
    trace = []
    table_peak = np.zeros(len(lays))
    close, start = {}, {}
    held = [[] for _ in lays]

    def sample(phase, last, live):
        c = sc.finger_contacts()
        fn = np.stack([c[f]["fn"] for f in FINGERS], axis=1)
        judge.update(fn * live[:, None], len(trace))
        trace.append(fn)
        np.maximum(table_peak, c["table_robot_N"] * live, out=table_peak)
        if phase == "hold" or (last and phase in ("grasp", "lift")):
            snapshots = monitor.snapshot(sc, vertices, np.flatnonzero(live))
            if phase == "grasp":
                close.update(snapshots)
            elif phase == "lift":
                start.update(snapshots)
            else:
                for i, snap in snapshots.items():
                    held[i].append(snap)

    rows = drive(sc, lays, centers, observed, decisions, sample)
    for i, state in start.items():
        check = monitor.summarize(close[i], state, held[i])
        at_lift = state["grip"] and not state["support"] and state["clearance_mm"] > 0
        rows[i].update(hold=check, outcome="held" if check["held"] else "lost" if at_lift else "no_lift")
    for i, row in enumerate(rows):
        if judge.broken[i]:
            row["outcome"] = "broke"
        row.update(
            table_N=float(table_peak[i]),
            damage_event=judge.event[i],
            peak_N=judge.max_sustained[i].tolist(),
            forces_N=[f[i].tolist() for f in trace[: row["steps"]]],
        )
    return rows


def observations(oid, item, mesh):
    return action_inputs.observations(oid, item, mesh, N, SEED)


def simulate(oid, lays, obs, decisions, *, source, seed, evaluate):
    D.P.require_5090()
    items = {oid: data.catalog()[oid]}
    robot = (ASSETS / "ur7e_xhand.urdf", read(ASSETS / "tactile_layout.json"))
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(ASSETS / "platform.urdf", None)),
        data.scene_assets(source, items),
    ):
        sc = scene.GraspScene(oid, len(lays), backend="gpu")
        try:
            contact_b.check_scene(sc, items[oid]["mu"])
            centers = W.centers(sc.center0, lays)
            view = SimpleNamespace(
                hull=np.asarray(sc.info["mesh"].convex_hull.vertices, float), centers=centers
            )
            actual = H.first_observations(oid, lays, view, seed)
            box = supports.bounds(sc.info.get("stand"))
            actual = action_inputs.with_support(actual, box)
            if W.digest(actual) != W.digest(obs):
                raise ValueError(f"{oid} 实际摆放和输入不匹配")
            if box is not None:
                hundred_c.check_cookie(sc)
            return evaluate(sc, lays, centers, np.stack([o["center"] for o in obs]), decisions)
        finally:
            sc.scene.destroy()


def worker(oid, lays, obs, decisions):
    rows = simulate(oid, lays, obs, decisions, source=D.OUT, seed=SEED, evaluate=execute)
    save(ROOT / oid / "results.json", dict(object=oid, seed=SEED, layouts=lays, rows=rows))


def report():
    root = ROOT if (ROOT / "protocol.json").exists() else LEGACY
    version = "共享抓取前输入" if root == ROOT else "原始输入"
    lines = [
        f"# action-A · Astra 直接输出关节位置（{version}）",
        "",
        "XHand 仿真，3 件训练物体各 3 个摆放。每次只取模型返回的一个动作序列，无重试。全程位置控制，五指的接触力只用于判分。",
        "",
        "| 物体 | 摆放 | 执行进度 | 夹持末腕误差 mm | 夹持末平均关节误差 rad | 结果 |",
        "|---|---:|---|---:|---:|---|",
    ]
    counts = Counter()
    complete = 0
    reasons = Counter()
    reached = 0
    names = data.catalog()
    for oid in CASES:
        saved = read(root / oid / "results.json")
        rows = saved["rows"]
        if saved["object"] != oid or saved["seed"] != SEED or [r["layout"] for r in rows] != list(range(N)):
            raise ValueError(f"{oid} 记录不完整")
        for row in rows:
            outcome = row["outcome"]
            counts[outcome] += 1
            if row["error"]:
                reasons[row["error"]] += 1
            complete += "hold" in row
            stage = "保持结束" if "hold" in row else ("无效" if outcome == "invalid" else f"{row['error']} 未到位")
            grasp = next((f for f in row["frames"] if f["phase"] == "grasp"), None)
            reached += grasp is not None
            wrist = f"{grasp['wrist_mm']:.2f}" if grasp else "—"
            hand = f"{grasp['hand_rad']:.3f}" if grasp else "—"
            lines.append(
                f"| {names[oid]['name']} | {row['layout']+1} | {stage} | {wrist} | {hand} | {LABEL[outcome]} |"
            )
    lines[2:2] = [
        f"有效动作 {9-counts['invalid']}/9，执行至夹持帧 {reached}/9，执行至保持结束 {complete}/9，"
        f"无损拿稳 {counts['held']}/9，损伤 {counts['broke']}/9。",
        "",
    ]
    if reasons:
        lines += ["", "中断或无效原因", *[f"- {k} × {v}" for k, v in reasons.items()]]
    lines += [
        "",
        "提起 5 cm，完整离台和指端接触保持 2 秒。从接近开始，任一指端连续 3 个控制采样超过阈值即判损。仅用于动作可执行性验证。",
        f"原始响应、轨迹和诊断保存在 5090 的 `{root}`。",
    ]
    text = "\n".join(lines) + "\n"
    (root / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def client_flags():
    flags = V.S.codex_flags("codex")
    if (
        not {"--output-schema", "--output-last-message", "--sandbox"} <= flags
        or not flags.intersection({"--image", "-i"})
        or not flags.intersection({"--model", "-m"})
        or not flags.intersection({"--config", "-c"})
    ):
        raise RuntimeError("需要支持图片、模型设置、只读模式和结构化回复的客户端")
    return flags


def run():
    print(D.P.require_5090(), flush=True)
    if not set(CASES) <= set(data.split()["train"]) or len(CASES) * N != 9:
        raise ValueError("本次仅三个训练物体、九个摆放")
    items = data.catalog()
    cards, photos, images = action_inputs.views(CASES)
    ROOT.mkdir(parents=True, exist_ok=True)
    meshes = {o: D.mesh_path(D.OUT, o) for o in CASES}
    freeze(
        ROOT / "protocol.json",
        dict(
            objects=cards,
            photos=photos,
            meshes={o: digest(m) for o, m in meshes.items()},
            seed=SEED,
            n=N,
            model=astra_model.MODEL,
            effort=astra_model.EFFORT,
            fingers=list(FINGERS),
            files={
                Path(f).name: digest(f)
                for f in [
                    __file__,
                    action.__file__,
                    action_inputs.__file__,
                    scene.__file__,
                    monitor.__file__,
                    damage.__file__,
                    D.TABLE,
                    data.SPLIT,
                ]
            },
        ),
    )
    pending = [o for o in CASES if not (ROOT / o / "results.json").exists()]
    if not pending:
        return report()
    flags = client_flags()
    scene.build()
    scene.build_platform()
    free = torch.cuda.mem_get_info(0)[0] / 2**30
    gpu = min(len(pending), max(1, int((free - 3) / 3.5)))
    failed = set()
    with ThreadPoolExecutor(max_workers=9) as vision, ProcessPoolExecutor(
        max_workers=gpu, mp_context=multiprocessing.get_context("spawn")
    ) as sims:
        tasks, jobs, batches = {}, {}, {}
        for oid in pending:
            folder = ROOT / oid
            folder.mkdir(exist_ok=True)
            lays, obs = observations(oid, items[oid], meshes[oid])
            save(folder / "observations.json", obs)
            batches[oid] = lays, obs, [None] * N
            for i, x in enumerate(obs):
                tasks[vision.submit(request, folder, i, x, cards[oid], images[oid], flags)] = oid, i
        for future in as_completed(tasks):
            oid, i = tasks[future]
            lays, obs, decisions = batches[oid]
            try:
                decisions[i] = future.result()
            except Exception as exc:
                failed.add(oid)
                print(oid, i + 1, "模型请求失败", repr(exc), flush=True)
                continue
            if all(d is not None for d in decisions):
                print(oid, "有效动作", sum(a is not None for a, _ in decisions), "/", N, flush=True)
                jobs[sims.submit(worker, oid, lays, obs, decisions)] = oid
        for future in as_completed(jobs):
            oid = jobs[future]
            try:
                future.result()
                print(oid, "已执行", flush=True)
            except Exception as exc:
                failed.add(oid)
                print(oid, "仿真失败", repr(exc), flush=True)
    if failed:
        raise SystemExit(f"未完成 {sorted(failed)}，保留已完成记录")
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["run", "report", "check-inputs"])
    cmd = parser.parse_args().cmd
    if cmd == "check-inputs":
        os.environ["FRONTEND_HOLDOUT"] = "1"
        action_inputs.check()
    elif cmd == "run":
        run()
    else:
        report()
