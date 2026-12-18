"""Identification by contact replay. Raw sensor gain and friction are confounded."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from .motion import capture, observe, review_frames
from .records import ROOT, read, write
from .signals import G, runs

GRID = np.array(
    [
        0.025,
        0.04,
        0.06,
        0.08,
        0.10,
        0.12,
        0.14,
        0.16,
        0.18,
        0.2,
        0.23,
        0.26,
        0.3,
        0.34,
        0.38,
        0.42,
        0.46,
        0.5,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.8,
        0.9,
        1.0,
        1.1,
        1.2,
        1.35,
        1.5,
        1.7,
        2.0,
    ]
)


def numbers(arr):
    return [round(float(v), 3) if np.isfinite(v) else None for v in arr]


def prepare(d, tracks):
    t = d["time"] - d["time"][0]
    z = d["z"]
    ys = np.array(
        [r["y"] if r else np.full_like(z, np.nan, dtype=float) for r in tracks]
    )
    diff = np.abs(ys[0] - ys[1])
    paired = np.isfinite(diff)
    agreeing = paired & (diff <= 15)
    obs = ys.mean(0)
    obs[~agreeing] = np.nan
    f = median_filter(d["forces"].sum(1), size=3, mode="nearest")
    # End the recording after clear opening. Do not follow a new manipulation.
    opened = next(
        (
            s.start
            for s in runs((d["gap"] > d["gap"][0] + 8) & (f < 0.3))
            if s.stop - s.start >= 3
        ),
        len(t),
    )
    stop = (
        len(t)
        if opened == len(t)
        else min(len(t), np.searchsorted(t, t[opened] + 0.45))
    )
    f[opened:] = 0
    # Sensor inconsistencies are retained in the trace and never fixed from object motion.
    ix = slice(0, stop)
    n = int(agreeing[ix].sum())
    err = float(np.median(diff[ix][paired[ix]])) if paired[ix].any() else None
    reason = None
    if n < 10 or n < 0.5 * stop or err is None or err > 10:
        reason = "双视角缺失或位移分歧过大"
    elif np.mean(d["others"][ix] > 0.3) > 0.1:
        reason = "其他手指持续承载"
    elif np.max(z[ix]) < 12 or np.sum(agreeing[ix] & (z[ix] > 10)) < 4:
        reason = "抬升有效帧不足"
    weak = agreeing & (obs > 15) & (z > 15) & (f < 0.15)
    mismatch = any(s.stop - s.start >= 4 for s in runs(weak[ix]))
    e = d["event"]
    return {
        "group": e["group"],
        "part": e["partition"],
        "landmark": (tracks[0] or {}).get("landmark", "center"),
        "start": d["a"],
        "pair": d["pair"],
        "stop": int(stop),
        "tracked": n,
        "disagreement_mm": err,
        "skip": reason,
        "weak_hold": mismatch,
        "saturation_fraction": float(d["sat"][ix].mean()),
        "t": t.round(6).tolist(),
        "z": numbers(z),
        "gap": numbers(d["gap"]),
        "N": numbers(f),
        "raw_N": d["forces"].round(3).tolist(),
        "front": numbers(ys[0]),
        "left": numbers(ys[1]),
        "obs": numbers(obs),
    }


def evidence(c, mass):
    """Find sustained holds and reviewable relative descent. No force-axis calibration implied."""
    t, z, y, f, gap, raw = (
        np.asarray(c[k], float)[: c["stop"]]
        for k in ("t", "z", "obs", "N", "gap", "raw_N")
    )
    windows = []
    for i in range(len(t)):
        j = np.searchsorted(t, t[i] + 0.33)
        if j >= len(t):
            break
        sl = slice(i, j + 1)
        if (
            np.min(raw[sl]) < 0.2
            or not np.all(np.isfinite(y[sl]))
            or np.ptp(gap[sl]) > 2
        ):
            continue
        if (
            min(y[sl]) > 15
            and min(z[sl]) > 15
            and np.ptp(z[sl]) < 4
            and np.ptp(y[sl]) < 6
        ):
            windows.append((mass * G / np.median(f[sl]), i, j))
    out = {"hold_ratio": None, "descent": None}
    if windows:
        ratio, i, j = max(windows)
        out.update(
            hold_ratio=float(ratio), hold_frames=[c["start"] + i, c["start"] + int(j)]
        )
    # Both cameras must see the drop while the fingertips stay in contact.
    for j in range(4, len(t)):
        i = np.searchsorted(t, t[j] - 0.6)
        for k in range(i, j - 2):
            sl = slice(k, j + 1)
            if (
                not np.all(np.isfinite(y[sl]))
                or y[k] < 15
                or np.ptp(gap[sl]) > 3
                or np.min(raw[sl]) < 0.2
            ):
                continue
            if all(
                c[key][k] - c[key][j] > max(10, z[k] - z[j] + 10)
                for key in ["front", "left"]
            ):
                out["descent"] = [int(k) + c["start"], j + c["start"]]
                return out
    return out


def split(clips):
    """For replay also reserve the last lift if the standard check has no lift."""
    keys = list(dict.fromkeys(tuple(c["group"]) for c in clips))
    if len(keys) > 1 and all(c["part"] == "fit" for c in clips):
        for c in clips:
            if tuple(c["group"]) == keys[-1]:
                c["part"] = "check"


def fast(c, mus, mass):
    """Vertical momentum update with unilateral ground and bounded contact impulse."""
    t, z, f = (np.asarray(c[k]) for k in ("t", "z", "N"))
    h = np.zeros((len(mus), len(t)))
    v = np.zeros(len(mus))
    for k, period in enumerate(np.diff(t)):
        count = int(np.ceil(period / 0.005))
        dt = period / count
        target = (z[k + 1] - z[k]) * 0.001 / period
        y = h[:, k].copy()
        for j in range(count):
            cap = (f[k] + (f[k + 1] - f[k]) * (j + 0.5) / count) * (dt / mass) * mus
            v -= G * dt
            v += np.clip(target - v, -cap, cap)
            y += v * dt
            v[y < 0] = 0
            y[y < 0] = 0
        h[:, k + 1] = y
    return h * 1000


def error(c, motion, lag=0):
    """Camera shift sensitivity, without interpolating invalid observations."""
    obs = np.array(c["obs"], float)[: c["stop"]]
    i = np.flatnonzero(np.isfinite(obs))
    i = i[(i + lag >= 0) & (i + lag < len(obs))]
    return np.abs(motion[:, i + lag] - obs[i]).mean(1)


def average(rows):
    return (
        np.mean([np.mean(values, axis=0) for values in rows.values()], axis=0)
        if rows
        else None
    )


def profile(clips, curves, part, lag=0):
    groups = {}
    for c, p in zip(clips, curves, strict=True):
        if c["skip"] or c["part"] != part:
            continue
        groups.setdefault(tuple(c["group"]), []).append(error(c, p, lag))
    return average(groups), len(groups)


def decision(scores, grid=GRID):
    # Avoid choosing a high friction on a nearly flat success plateau.
    band = grid[scores <= min(scores) + 1.0]
    trial = grid[np.flatnonzero(scores <= min(scores) + 0.25)[0]]
    return {"trial": float(trial), "near_mm1": [float(min(band)), float(max(band))]}


def assess(clips, curves, prior, backend):
    """Columns are GRID, followed by the original coefficient. No check data in decision."""
    curves = [
        np.vstack([q, np.maximum(c["z"], 0), np.zeros(len(c["z"]))])
        for c, q in zip(clips, curves, strict=True)
    ]
    fit, n = profile(clips, curves, "fit")
    info = {
        "backend": backend,
        "baseline_mu": prior,
        "grid": GRID.tolist(),
        "fit_groups": n,
        "trial": None,
        "near_mm1": None,
        "status": "无可靠拟合段",
    }
    at = None
    if n:
        info.update(decision(fit[: len(GRID)]))
        lo, hi = info["near_mm1"]
        at = list(GRID).index(info["trial"])
        sensitivity = [
            decision(profile(clips, curves, "fit", lag)[0][: len(GRID)])["trial"]
            for lag in [-1, 1]
        ]
        train = [c for c in clips if c["part"] == "fit" and not c["skip"]]
        issues = []
        if lo == GRID[-1]:
            issues.append("最优值触及上限")
        elif hi == GRID[-1]:
            issues.append("只有下侧约束" if lo > GRID[0] else "响应近乎平坦")
        elif lo == GRID[0]:
            issues.append("触及搜索下界")
        elif hi / lo > 2:
            issues.append("低误差范围宽")
        if (
            max(sensitivity + [info["trial"]]) / min(sensitivity + [info["trial"]])
            > 1.5
        ):
            issues.append("对时差敏感")
        if any(c["weak_hold"] for c in train):
            issues.append("弱读数悬停")
        if any(c["saturation_fraction"] > 0.1 for c in train):
            issues.append("触觉饱和")
        if n < 2:
            issues.append("仅一组拟合")
        if min(fit[-2:]) <= fit[at]:
            issues.append("简单基线同等或更好")
        info.update(lag_trials=sensitivity, status="、".join(issues) or "待独立标定")
    check, m = profile(clips, curves, "check")
    info["check_groups"] = m

    def scores(p):
        if p is None:
            return None
        return {
            "grid_mae_mm": numbers(p[:-3]),
            "base_mm": float(p[-3]),
            "trial_mm": float(p[at]) if at is not None else None,
            "stick_mm": float(p[-2]),
            "floor_mm": float(p[-1]),
        }

    for c, p in zip(clips, curves, strict=True):
        c[backend] = {
            "bank": p[:-3].round(2).tolist(),
            "base": numbers(p[-3]),
            "trial": numbers(p[at]) if at is not None else None,
            "scores": scores(error(c, p)) if not c["skip"] else None,
        }
    info.update(fit=scores(fit), check=scores(check))
    if at is None or not m:
        verdict = "缺乏独立对照"
    elif check[at] >= check[-3]:
        verdict = "留出误差未降低"
    elif check[at] >= min(check[-2:]):
        verdict = "未超过简单基线"
    else:
        verdict = "留出误差较小，仍待标定"
    info["verdict"] = verdict
    return info


def native(clips, grid, mass):
    """Run Genesis separately from mesh gravity checks, which require their own scene."""
    with tempfile.TemporaryDirectory() as temp:
        f = Path(temp) / "task.json"
        write(
            f,
            [
                dict(mass=mass, mus=grid.tolist(), **{k: c[k] for k in ("t", "z", "N")})
                for c in clips
            ],
        )
        subprocess.run(
            [sys.executable, "-m", "scripts.phone_physics.rig", str(f)],
            check=True,
            cwd=ROOT,
        )
        return [np.array(p) for p in read(f)]


def identify(traces, summaries, mass, prior, use_native, media):
    clips = []
    if not mass:
        return {"clips": [], "reason": "缺少称重"}
    for ep, s in zip(traces, summaries, strict=True):
        for d in capture(ep, s):
            tracks = observe(d)
            clip = prepare(d, tracks)
            if not clip["skip"]:
                clip.update(evidence(clip, mass))
            clips.append(clip)
            if media is not None:
                media.append(review_frames(d, tracks))
    if not clips:
        return {"clips": [], "reason": "无符合条件的双指抬升"}
    split(clips)
    grid = np.r_[GRID, prior]
    info = {
        "clips": clips,
        "fast": assess(clips, [fast(c, grid, mass) for c in clips], prior, "fast"),
    }
    if use_native:
        info["genesis"] = assess(clips, native(clips, grid, mass), prior, "genesis")
    return info


def shared_model(replays):
    """One vote per development object. Each loss uses fitting groups only."""
    pooled = {}
    for key in ["fast", "genesis"]:
        profiles = [
            p[key]["fit"]["grid_mae_mm"]
            for p in replays
            if p.get("split") != "validation" and key in p and p[key]["fit"]
        ]
        if profiles:
            pooled[key] = dict(
                objects=len(profiles), **decision(np.mean(profiles, axis=0))
            )
    return pooled


def transfer(info, model):
    for key, policy in model.items():
        if key not in info:
            continue
        at = GRID.tolist().index(policy["trial"])
        info[key]["transfer"] = policy
        for s in [
            info[key]["fit"],
            info[key]["check"],
            *(c[key]["scores"] for c in info["clips"]),
        ]:
            if s is not None:
                s["transfer_mm"] = s["grid_mae_mm"][at]
        for c in info["clips"]:
            c[key]["transfer"] = c[key]["bank"][at]
