"""Build one contact ledger and independent observations for behavior evaluation."""

import cv2
import numpy as np
from .records import read
from .assets import digest
from .contact_fit import segments
from .contact_pose import observe, register
from .hand_response import records
from .motion import decode, source, locate
from .behavior_model import command, target


def ledger(p, replay):
    assignments = {}
    for ep in p["episodes"]:
        for x in ep["actions"]:
            g = tuple(x["group"])
            if assignments.setdefault(g, x["partition"]) != x["partition"]:
                raise ValueError("基础批次同一接触跨分区")
    orig = assignments.copy()
    for c in replay["clips"]:
        g = tuple(c["group"])
        if g not in assignments or c["part"] not in ("fit", "check"):
            raise ValueError("回放出现未知接触组")
        if c["part"] == "check":
            assignments[g] = "check"
    rows = []
    for c in replay["clips"]:
        g = tuple(c["group"])
        c["part"] = assignments[g]
        # Do not choose the second finger retrospectively by its future load.
        if c["pair"] != [0, 1]:
            c["skip"] = "该版本只验证拇指和食指"
        rows.append(
            dict(group=list(g), part=c["part"], start=c["start"], skip=c["skip"])
        )
    return dict(
        groups=[
            dict(group=list(g), source=orig[g], part=v) for g, v in assignments.items()
        ],
        clips=rows,
    )


def eligible(p, partition):
    used = {r["part"] for r in partition["clips"] if not r["skip"]}
    if p["prior"]["model"] != "fem":
        return "刚体保留为手指响应标定参考"
    if p["geometry"]["thin_shell"]:
        return "薄壁件不使用实体接触模型"
    if used != {"fit", "check"}:
        return "缺少分开的可用拟合与留出抓取组"
    if not p["prior"].get("E_Pa"):
        return "缺少弹性初值"
    return None


def pixel_tracks(clips, s):
    """Independent of later hand/object poses. Same initial crop throughout the clip."""
    result = [{} for c in clips]
    if not clips:
        return result
    for cam in ("front", "left"):
        path = source(s.ep, cam)
        if not path or digest(path) != s.summary["replay_video_sha256"][cam]:
            raise ValueError("真机视频变化")
        refs = [None] * len(clips)
        arrays = [np.full((len(c.time), 2), np.nan) for c in clips]
        centers = [np.array(c.pose["views"][cam]["center_px"]) for c in clips]
        last = max(c.meta["start"] + len(c.time) for c in clips)
        for k, img in decode(path, last):
            for i, c in enumerate(clips):
                j = k - c.meta["start"]
                if not 0 <= j < len(c.time):
                    continue
                # Keep the crop fixed in camera coordinates. Never center on the predicted trajectory.
                crop = cv2.getRectSubPix(
                    img, (288, 304), tuple(centers[i] - [0.5, 32.5])
                )
                obs = locate(crop, np.array([144, 184]), refs[i])
                if obs:
                    if j == 0:
                        refs[i] = obs
                    arrays[i][j] = obs["point"]
        for i, arr in enumerate(arrays):
            if refs[i] and np.isfinite(arr[:, 0]).mean() >= 0.6:
                result[i][cam] = arr - arr[0]
    return result


def samples(folder, p, replay, model, part):
    # Recreate from the reviewed records. Do not use any previous per-object E or mu fit.
    prior = dict(p["prior"], mass_kg=p["measured_mass_kg"])
    result = []
    for s in records(folder, p):
        clips = [
            c
            for c in segments(s, replay, model, p["geometry"])
            if c.meta["part"] == part
        ]
        if not clips:
            continue
        observe(clips, s)
        register([(folder, p, clips, None)], model)
        tracks = pixel_tracks(clips, s)
        for c, views in zip(clips, tracks, strict=True):
            result.append((c, command(c, prior, model), target(c, s, views)))
    if not result:
        raise ValueError("缺少可用片段")
    return result


def quality(p, data):
    why = []
    if p["geometry"]["sphericity"] < 0.9:
        why.append("外形偏离椭球，近似接触仅供诊断")
    for c, cmd, obs in data:
        if min(v["registered"]["iou"] for v in c.pose["views"].values()) < 0.50:
            why.append("首帧轮廓重合率过低")
        if max(map(abs, c.pose["gap_residual_mm"])) > 1:
            why.append("初始双指间隙误差超过 1 mm")
        if len(obs.views) < 2:
            why.append("双视角轨迹不足")
        if not obs.loading.any():
            why.append("初始连续加载不足")
    return sorted(set(why))
