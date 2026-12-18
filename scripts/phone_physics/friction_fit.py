"""Provisional SDK-axis Coulomb ratios. Never publish as calibrated contact parameters."""

from collections import Counter
from itertools import pairwise

import numpy as np

from .friction_zero import audit
from .joint_sensors import normals

MIN_NORMAL = 0.8  # N; exclude small denominators, using SDK's 0.1 N steps
MIN_SHEAR = 0.3
MIN_TRAVEL = 1.8  # pixels, projected onto the marked sliding axis
MIN_DURATION = 0.30


def slope(n, shear):
    """L1 fit of shear = mu * n. The weighted median avoids squaring large loads."""
    if not len(n) or np.any(n <= 0):
        raise ValueError("正压力不足")
    order = np.argsort(shear / n)
    k = order[np.searchsorted(np.cumsum(n[order]), n.sum() * 0.5)]
    return float(shear[k] / n[k])


def local_axes(layout, j, pressure):
    # Sensitivity test only. The orientation of the actual deformed contact isn't measured.
    axis = normals(layout)[j] @ np.asarray(layout[j]["sensor_to_link_rotation"])
    u = pressure @ axis
    return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)


def series(t, force, raw, axes, stage, *, min_normal=MIN_NORMAL, baseline=None):
    if baseline is None:
        baseline = audit(t, force, raw)
    f = baseline["force"]
    n = f[:, 2]
    ft = np.linalg.norm(f[:, :2], axis=1)
    sat = (
        (np.abs(force[:, :2]) >= 12.7).any(1)
        | (force[:, 2] >= 25.5)
        | (raw[:, :, 2].max(1) >= 255)
        | (np.abs(raw[:, :, :2]) >= 127).any((1, 2))
    )
    in_stage = (t >= stage[0]) & (t <= stage[1])
    loaded = (
        in_stage
        & ~baseline["blocked"]
        & (n >= min_normal)
        & ~sat
        & ((baseline["pressure"] > 0).sum(1) >= 3)
    )
    usable = loaded & (ft >= MIN_SHEAR)
    # Repeated SDK reads are NOT additional observations of independent slip.
    change = np.r_[False, np.any(force[1:] != force[:-1], axis=1)]
    return {
        "t": t,
        "baseline": baseline,
        "f": f,
        "n": n,
        "ft": ft,
        "axes": axes,
        "saturated": sat,
        "loaded": loaded,
        "valid": usable,
        "change": change,
    }


def motion_groups(ft, motion, data, direction=1):
    """One bout per contiguous, unidirectional loaded pass. No sliding labels from force alone."""
    t = data["t"]
    ids = np.searchsorted(t, ft).clip(max=len(t) - 1)
    m = np.isfinite(motion) & (motion * direction >= 0.20) & data["loaded"][ids]
    m[[0, -1]] = False  # a one-frame timing audit needs both neighbors
    idx = np.flatnonzero(m)
    groups = []
    for k in idx:
        if (
            not groups
            or ft[k] - ft[groups[-1][-1]] > 0.21
            or np.any(direction * motion[groups[-1][-1] + 1 : k] < -0.30)
        ):
            groups.append([])
        groups[-1].append(k)
    return [np.array(x) for x in groups]


def review(data, ft, motion, group, direction, min_travel=MIN_TRAVEL):
    t = data["t"]
    a, b = group[0], group[-1]
    start, end = ft[a], ft[b]
    travel = float(
        direction * motion[group].sum() / 2
    )  # each observation spans two video frames
    r = {
        "start_s": float(start),
        "end_s": float(end),
        "frame_start": int(a),
        "frame_end": int(b),
        "direction": int(direction),
        "path_px": travel,
        "flow_frames": len(group),
        "reason": "",
    }

    def reject(reason):
        r["reason"] = reason
        return r

    if end - start < MIN_DURATION or len(group) < 5 or travel < min_travel:
        return reject("运动短或弱")
    if len(group) < 0.65 * (b - a + 1):
        return reject("跟踪不连续")
    # Exclude the acceleration & release edges using time alone, before examining the ratio.
    trim = int((b - a) * 0.15)
    a += trim
    b -= trim
    start, end = ft[a], ft[b]
    r.update(fit_start_s=float(start), fit_end_s=float(end))
    span = (t >= start) & (t <= end)
    if data["baseline"]["blocked"][span].any():
        return reject("跨越空载或残留隔离区")
    if data["saturated"][span].any() or np.diff(t[span]).max(initial=0) > 0.04:
        return reject("饱和或采样中断")
    mask = span & data["valid"]
    if mask.sum() < 0.70 * span.sum() or data["change"][mask].sum() < 5:
        return reject("有效切向力或更新不足")
    if data["baseline"]["info"]["tail_confirmed"]:
        r["residual_overlap"] = float(np.median(data["baseline"]["overlap"][mask]))
    f = data["f"][mask]
    n, shear = data["n"][mask], data["ft"][mask]
    if np.linalg.norm(f[:, :2].sum(0)) < 0.87 * shear.sum():
        return reject("剪切方向变化")
    # A gap in force packets must not appear as a steady, precisely estimated ramp.
    if np.max(np.diff(np.r_[start, t[mask & data["change"]], end])) > 0.20:
        return reject("力更新间隔过长")
    ratio = shear / n
    mu = slope(n, shear)
    r.update(
        ratio=mu,
        load_N=float(np.median(n)),
        tangent_N=float(np.median(shear)),
        fy_N=float(np.median(f[:, 1])),
        updates=int(data["change"][mask].sum()),
        start_hf=int(np.searchsorted(t, start)),
        end_hf=int(np.searchsorted(t, end, "right") - 1),
    )
    q10, q90 = np.percentile(ratio, [10, 90])
    if q90 - q10 > 0.60 * mu + 0.08:
        return reject("力比波动大")
    axes = data["axes"][mask]
    local_n = (axes * f).sum(1)
    ok = local_n >= MIN_NORMAL
    r["local_proxy"] = (
        slope(local_n[ok], np.linalg.norm((f - local_n[:, None] * axes)[ok], axis=1))
        if ok.mean() >= 0.7
        else None
    )
    r["tilt_deg"] = float(np.median(np.rad2deg(np.arccos(axes[:, 2].clip(-1, 1)))))
    shifts = []
    for d in [-1, 1]:
        valid = (t >= ft[a + d]) & (t <= ft[b + d]) & data["valid"]
        if valid.sum() < 0.65 * span.sum():
            return reject("前后移一帧时有效载荷不足")
        shifts.append(slope(data["n"][valid], data["ft"][valid]))
    r["shifted"] = shifts
    if max(abs(x - mu) for x in shifts) > 0.2 * mu:
        return reject("对时间偏移敏感")
    return r


def summary(rows, data):
    kept = [r for r in rows if not r["reason"]]

    def median(x):
        return float(np.median(x)) if len(x) else None

    vals = np.asarray([r["ratio"] for r in kept])
    n = data["n"]
    ft = data["ft"]
    valid = data["loaded"]
    result = {
        "n_passes": len(kept),
        "mu_k": None,
        "mu_s": None,
        "mu_k_proxy": median(vals),
        "range_proxy": [float(min(vals)), float(max(vals))] if len(vals) else None,
        "directions": [
            median([r["ratio"] for r in kept if r["direction"] == k]) for k in (1, -1)
        ],
        "local_proxy": median(
            [r["local_proxy"] for r in kept if r["local_proxy"] is not None]
        ),
        "final_fz_N": data["baseline"]["info"]["final_raw_N"][2],
        "zero_audit": data["baseline"]["info"],
        "baseline_loaded": median(ft[valid] / n[valid]),
        "rejected": dict(Counter(r["reason"] for r in rows if r["reason"])),
        "issues": [],
    }
    issues = result["issues"]
    zero = result["zero_audit"]
    if zero["tail_from_s"] is not None:
        issues.append(
            "末段空载残留已隔离" if zero["tail_confirmed"] else "末段载荷未确认，已隔离"
        )
    overlap = any(r.get("residual_overlap", 0) >= 0.70 for r in kept)
    if overlap:
        issues.append("触点与空载残留重叠，需复核")
    if zero["compensated_s"]:
        issues.append("已按前后空载校正")
    if len(vals) < 3:
        issues.append("可用趟数不足 3")
    if len(vals) > 1:
        result["last_pass_error"] = abs(
            float(np.median(vals[:-1])) - float(vals[-1])
        ) / float(vals[-1])
        result["loo_error"] = float(
            np.median(
                [abs(np.median(np.delete(vals, k)) - v) / v for k, v in enumerate(vals)]
            )
        )
        result["rel_iqr"] = float(
            np.ptp(np.percentile(vals, [25, 75])) / np.median(vals)
        )
        if result["rel_iqr"] > 0.30:
            issues.append("趟间波动大")
    if not kept:
        issues.append("没有通过筛选的片段")
    elif None in result["directions"]:
        issues.append("仅单向")
    elif np.ptp(result["directions"]) > 0.30 * result["mu_k_proxy"]:
        issues.append("往返差异大")
    if kept and any(
        r["local_proxy"] is None
        or abs(r["local_proxy"] - r["ratio"]) > 0.25 * r["ratio"]
        for r in kept
    ):
        issues.append("接触法向敏感")
    if len(vals) < 3:
        result["status"] = "insufficient"
    elif (
        result["rel_iqr"] > 0.30 or result["loo_error"] > 0.25 or "往返差异大" in issues
    ):
        result["status"] = "unstable"
    elif overlap:
        result["status"] = "review"
    elif None in result["directions"]:
        result["status"] = "one_way"
    else:
        result["status"] = "repeatable_proxy"
    return result


def analyze(data, ft, motion, *, min_travel=MIN_TRAVEL):
    rows = [
        review(data, ft, motion, g, d, min_travel)
        for d in (1, -1)
        for g in motion_groups(ft, motion, data, d)
    ]
    rows.sort(key=lambda x: x["start_s"])
    return summary(rows, data), rows


def paired_check(rows, data, pressure, xyz):
    """Diagnostic only. Pair opposite passes close in time, position and axial load.

    For truly opposite sliding at the same normal, the two unit forces span
    2*atan(mu). Changes in the contact center or loading invalidate that model.
    One vote per pair, irrespective of the number of HF reads.
    """
    events = [r for r in rows if not r["reason"]]
    result = []
    for first, second in pairwise(events):
        if (
            first["direction"] == second["direction"]
            or second["start_s"] - first["end_s"] > 2.0
        ):
            continue
        vectors = []
        centers = []
        loads = []
        for event in (first, second):
            start = event["start_hf"]
            end = event["end_hf"]
            ix = np.arange(start, end + 1)
            ix = ix[data["valid"][ix]]
            p = pressure[ix]
            center = p @ xyz / p.sum(axis=1)[:, None]
            centers.append(np.median(center, 0))
            f = data["f"][ix]
            u = np.median(f / np.linalg.norm(f, axis=1)[:, None], 0)
            vectors.append(u / max(np.linalg.norm(u), 1e-9))
            loads.append(np.median(f[:, 2]))
        a, b = vectors
        dot = a[:2] @ b[:2] / max(np.linalg.norm(a[:2]) * np.linalg.norm(b[:2]), 1e-9)
        gap = float(np.linalg.norm(centers[0] - centers[1]))
        factor = float(max(loads) / min(loads))
        issues = []
        if dot > -0.85:
            issues.append("剪切不反向")
        if gap > 3:
            issues.append("接触中心变化超过 3 mm")
        if factor > 1.5:
            issues.append("轴向载荷相差超过 1.5 倍")
        result.append(
            {
                "start_s": first["start_s"],
                "return_s": second["start_s"],
                "cop_gap_mm": gap,
                "load_factor": factor,
                "issues": issues,
                "angle_proxy": (
                    None
                    if issues
                    else float(np.tan(0.5 * np.arccos(np.clip(a @ b, -1, 1))))
                ),
            }
        )
    return result
