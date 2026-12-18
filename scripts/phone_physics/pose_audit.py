"""Initial placement control experiment on a frozen, upright tabletop grasp.

This is a post-hoc diagnostic. Assume +Z up ONLY when an identifiable
landmark and the recorded views justify it. Do not tune for lift outcome.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .assets import digest
from .behavior import snapshot
from .behavior_data import ledger
from .behavior_model import command
from .behavior_step import curves
from .contact_fit import lifted, segments
from .contact_pose import CAMS, asset, heights, observation, outline, residuals, signed
from .grip_drive import pads
from .hand_response import records
from .harness import reserve
from .motion import decode, project, source
from .records import RESULTS, ROOT, read, write


def locate_mm(views, bias, seed, z=None):
    """Stereo location of a silhouette center, with optional table support."""

    def center(x):
        return np.r_[x, z] if z is not None else x

    def residual(x):
        return np.hstack(
            [
                project(center(x)[None] * 0.001, k)[0][0] + bias[k] - views[k]
                for k in CAMS
            ]
        )

    res = least_squares(
        residual, seed if z is None else seed[:2], loss="soft_l1", f_scale=2.0
    )
    if not res.success or np.linalg.matrix_rank(res.jac) < len(res.x):
        raise ValueError("双视角定位失败")
    return center(res.x), float(np.linalg.norm(res.fun))


def pose_metrics(images, mesh, R, center, bias):
    return {
        k: residuals(outline(mesh[0], R, center * 0.001, bias[k], k), images[k])["iou"]
        for k in CAMS
    }


def precontact(rec, c, bias, old):
    a = c.meta["start"]
    ids = [
        i
        for i in range(a - 22, a - 3, 3)
        if i >= 0 and np.max(rec.ep.touch[i, :2, 2]) < 0.15
    ]
    if len(ids) < 3:
        raise ValueError("起点前缺少双指低载荷帧")
    frames = {i: {} for i in ids + [a]}
    for k in CAMS:
        f = source(rec.ep, k)
        if digest(f) != rec.summary["replay_video_sha256"][k]:
            raise ValueError("相机记录变化")
        for index, frame in decode(f, a + 1):
            if index in frames:
                ob = observation(frame, np.array(old["views"][k]["center_px"]))
                if ob:
                    frames[index][k] = ob
    if len(frames[a]) != 2:
        raise ValueError("缺少首帧")
    first = frames.pop(a)
    seed = np.array(old["xyz_m"]) * 1000
    observations = {}
    for t, views in frames.items():
        if len(views) != 2:
            continue
        pos, error = locate_mm({k: v["center"] for k, v in views.items()}, bias, seed)
        if error <= 6:
            observations[t] = pos
    if len(observations) < 3:
        raise ValueError("缺少稳定的双视角观测")
    xyz = np.median(list(observations.values()), axis=0)
    keep = [t for t, p in observations.items() if np.linalg.norm(xyz - p) <= 6]
    if len(keep) < 3:
        raise ValueError("接触前物体移动或定位不稳")
    return {i: frames[i] for i in keep}, first, observations


def upright(pre, mesh, bias, seed):
    # Fixed visual hypothesis. Orient the authored upright asset about the
    # vertical using free-view silhouettes. Keep the angle grid fixed.
    z = 200 - mesh[0][:, 2].min()
    pts = [
        locate_mm({k: v["center"] for k, v in views.items()}, bias, seed, z)[0]
        for views in pre.values()
    ]
    center = np.median(pts, axis=0)
    choices = Rotation.from_euler(
        "z", np.arange(0, 360, 5)[:, None], degrees=True
    ).as_matrix()

    def score(R):
        masks = {
            cam: outline(mesh[1], R, center * 0.001, bias[cam], cam) for cam in CAMS
        }
        return np.mean(
            [residuals(masks[k], v[k])["iou"] for v in pre.values() for k in CAMS]
        )

    return center, max(choices, key=score)


def settings(base, position, rotation, xyz):
    cfg = base.copy()
    cfg[6:8] = (position[:2] * 0.001).tolist()
    cfg[11:15] = np.roll(Rotation.from_matrix(rotation).as_quat(), 1).tolist()
    cfg[15] = float(heights(xyz, rotation[None])[0] * 0.001)
    return cfg


def gaps_mm(cfg, cloud):
    R = Rotation.from_quat(np.roll(cfg[11:15], -1)).as_matrix()
    center = np.r_[cfg[6:8], 0.2 + cfg[15]]
    return 1000 * (signed(cloud, R, np.array(cfg[8:11]), center).min(1) - cfg[16])


def approach(rec, c, cmd, start):
    """Additional control only. Measured arm and finger path before t0,
    then the same frozen trajectory. No target force injected."""
    ep = rec.ep
    a = c.meta["start"]
    stamp = ep.t + (ep.hand_lag_s if ep.hand_lag_s is not None else 0.0)
    arm = np.array([np.interp(stamp[start:a], ep.t, row) for row in ep.arm.T]).T
    q = ep.joints[start:a]
    pre = pads(q, c.meta["pair"], arm)
    from types import SimpleNamespace

    clip = SimpleNamespace(
        time=stamp[start : a + len(c.time)] - stamp[start],
        paths={"governed": np.concatenate([pre, cmd.cloud])},
        angles={"governed": np.vstack([np.c_[arm, q], c.angles["governed"]])},
    )
    return clip, np.r_[np.full(a - start, cmd.limit[0]), cmd.limit]


def run(ref, name, clip_index):
    cv2.setNumThreads(1)
    proto = read(ref / "protocol.json")
    if proto["code"] != snapshot() or not proto["engine"].startswith("Genesis"):
        raise ValueError("需要同版 Genesis 主实验")
    model = read(ref / "calibration.json")
    if digest(ref / "calibration.json") != proto["calibration"]:
        raise ValueError("标定变化")
    rows = read(ref / "summary.json")["objects"]
    r = next(x for x in rows if x["name"] == name and not x["skip"])
    folder = RESULTS / r["directory"]
    path = ref / "objects" / (name + ".json")
    if digest(path) != r["sha256"] or digest(folder / "physics.json") != r["source"]:
        raise ValueError("来源变化")
    inputs = (
        proto["inputs"]
        if r["split"] == "fit"
        else read(ref / "validation.json")["inputs"]
    )
    for file in ["replay.json", "smoke.obj"]:
        if digest(folder / file) != inputs[str((folder / file).relative_to(ROOT))]:
            raise ValueError("回放输入变化")
    p = read(folder / "physics.json")
    mesh = asset(p)
    replay = read(folder / "replay.json")
    ledger(p, replay)
    frozen = read(path)["clips"][clip_index]
    old = frozen["pose"]
    if old["asset_sha256"] != mesh[3]:
        raise ValueError("贴图或网格变化")
    rec, c = next(
        (s, c)
        for s in records(folder, p)
        for c in segments(s, replay, model, p["geometry"])
        if c.meta["group"] == frozen["group"] and c.meta["start"] == frozen["start"]
    )
    c.pose = old
    cmd = command(c, dict(p["prior"], mass_kg=p["measured_mass_kg"]), model)
    cmd.cfg[5] = r["step_s"]
    base = cmd.settings(r["params"]["prior"])
    bias = model["camera_bias_px"]
    x = np.array(old["xyz_m"]) * 1000
    R = Rotation.from_quat(np.roll(old["wxyz"], -1)).as_matrix()
    pre, first, obs = precontact(rec, c, bias, old)
    center, Q = upright(pre, mesh, bias, x)
    if abs(center[2] - np.median(list(obs.values()), axis=0)[2]) > 10:
        raise ValueError("接触前高度与直立桌面假设冲突")
    configs = {
        "original": base,
        "xy": settings(base, center, R, mesh[0]),
        "rotation": settings(base, x, Q, mesh[0]),
        "both": settings(base, center, Q, mesh[0]),
    }
    out = reserve("pose_audit")
    print(out, flush=True)
    report = {
        "name": name,
        "source": ref.name,
        "source_sha256": digest(path),
        "clip": clip_index,
        "start": c.meta["start"],
        "material": r["params"]["prior"],
        "mass_kg": p["measured_mass_kg"],
        "pre_frames": list(pre),
        "pre_xyz_mm": {str(t): obs[t].tolist() for t in pre},
        "xy_change_mm": float(np.linalg.norm(center[:2] - x[:2])),
        "bias_px": bias,
        "configs": configs,
        "upright_assumption": True,
        "no_writeback": True,
    }
    write(out / "protocol.json", report)
    frozen_sha = digest(out / "protocol.json")
    extension, limit = approach(rec, c, cmd, min(pre))
    trials = [
        {"clip": 0, "drive": "governed", "effort_N": cmd.limit, "config": cfg}
        for cfg in configs.values()
    ]
    trials.append(
        {"clip": 1, "drive": "governed", "effort_N": limit, "config": configs["both"]}
    )
    outputs = curves(
        folder / "smoke.obj", p["measured_mass_kg"], [c, extension], trials
    )
    if digest(out / "protocol.json") != frozen_sha:
        raise ValueError("实验中设置变化")
    if not np.allclose(
        outputs[0][:, :3], frozen["results"]["prior"]["xyz_m"], atol=1e-6, rtol=0
    ):
        raise ValueError("未复现原始轨迹")
    summary = {}
    for key, trial, y in zip([*configs, "approach"], trials, outputs, strict=True):
        cfg = trial["config"]
        gap = gaps_mm(
            cfg, cmd.cloud[0] if trial["clip"] == 0 else extension.paths["governed"][0]
        )
        y = y[-len(c.time) :]
        rot = Rotation.from_quat(np.roll(y[0, 5:9], -1)).as_matrix()
        iou = pose_metrics(first, mesh, rot, y[0, :3] * 1000, bias)
        z = 1000 * (y[:, 2] - y[0, 2])
        summary[key] = {
            "iou": iou,
            "initial_gap_mm": gap.tolist(),
            "start_mm": (y[0, :3] * 1000).tolist(),
            "peak_mm": float(max(z)),
            "lifted": lifted(z),
            "height_mae_mm": float(np.nanmean(abs(z - c.observed))),
            "displacement_1frame_mm": float(1000 * np.linalg.norm(y[1, :2] - y[0, :2])),
            "simulated_dual_contact_frames": int(((y[1:, 3:5] >= 0.25).all(1)).sum()),
            "xyz_m": y[:, :3].tolist(),
            "wxyz": y[:, 5:9].tolist(),
            "force_N": y[:, 3:5].tolist(),
        }
        print(
            key,
            {
                k: v
                for k, v in summary[key].items()
                if k not in ["xyz_m", "wxyz", "force_N"]
            },
            flush=True,
        )
    write(
        out / "summary.json",
        {"protocol": frozen_sha, "results": summary, "observed_z_mm": frozen["z"]},
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--upright", required=True, metavar="OBJECT")
    parser.add_argument("--clip", type=int, default=0)
    args = parser.parse_args()
    out = run(args.ref, args.upright, args.clip)
