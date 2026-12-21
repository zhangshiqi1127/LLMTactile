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
    group_ids = data["baseline"]["group_ids"][ids]
    m = np.isfinite(motion) & (motion * direction >= 0.20) & data["loaded"][ids]
    m[[0, -1]] = False  # a one-frame timing audit needs both neighbors
    idx = np.flatnonzero(m)
    groups = []
    for k in idx:
        if (
            not groups
            or group_ids[k] != group_ids[groups[-1][-1]]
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
    base = data["baseline"]
    ids = np.unique(base["group_ids"][mask])
    if len(ids) != 1 or not ids[0]:
        return reject("跨组或缺少可用触觉")
    r.update(base["groups"][int(ids[0])])
    if base["info"]["tail_confirmed"]:
        r["residual_overlap"] = float(np.median(base["overlap"][mask]))
        # Keep the spatial diagnostic, but a sustained return breaks temporal continuity.
        r["tail_separated"] = any(
            start > end and stop < base["info"]["unloaded"][-1]["start_s"]
            for start, stop in base["info"]["quiet_s"]
        )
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


def residual_risk(row):
    return row.get("residual_overlap", 0) >= 0.70 and not row.get(
        "tail_separated", False
    )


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
    overlap = any(residual_risk(r) for r in kept)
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


def direction_test(rows):
    """Same leave-one-pass-out folds. Do not let a long pass vote more often."""
    clean = [r for r in rows if not r["reason"] and not residual_risk(r)]
    y = np.array([r["ratio"] for r in clean])
    d = np.array([r["direction"] for r in clean])
    result = {
        "clean_passes": len(clean),
        "pooled_error": None,
        "direction_error": None,
        "forward": None,
        "reverse": None,
    }
    for key, sign in (("forward", 1), ("reverse", -1)):
        if (d == sign).sum() >= 3:
            result[key] = float(np.median(y[d == sign]))
    if min((d == 1).sum(), (d == -1).sum()) < 3:
        return result
    folds = []
    for i, actual in enumerate(y):
        other = np.arange(len(y)) != i
        pooled, specific = np.median(y[other]), np.median(y[other & (d == d[i])])
        folds.append(
            {
                "start_s": clean[i]["start_s"],
                "actual": float(actual),
                "pooled": float(pooled),
                "by_direction": float(specific),
            }
        )
    for k, key in (("pooled_error", "pooled"), ("direction_error", "by_direction")):
        result[k] = float(
            np.median([abs(r[key] - r["actual"]) / r["actual"] for r in folds])
        )
    result["folds"] = folds
    return result


def matched_pairs(
    rows, data, pressure, xyz, *, max_gap=3.0, max_ratio=1.5, max_pause_s=None
):
    """Compare small patches at similar load. Assignment never uses fitted mu."""
    from scipy.optimize import linear_sum_assignment

    def windows(r):
        start, end = r["fit_start_s"], r["fit_end_s"]
        blocks = max(1, int((end - start) / 0.15))
        edges = np.linspace(start, end, blocks + 1)
        for a, b in pairwise(edges):
            ix = np.arange(*np.searchsorted(data["t"], [a, b]))
            ids = ix[data["valid"][ix]]
            if len(ids) < max(6, 0.8 * len(ix)) or data["change"][ids].sum() < 2:
                continue
            f, p = data["f"][ids], pressure[ids]
            u = np.median(f / np.linalg.norm(f, axis=1)[:, None], 0)
            center = np.median((p @ xyz) / p.sum(1)[:, None], 0)
            yield (a + b) / 2, center, np.median(f[:, 2]), u / np.linalg.norm(u)

    sides = [
        [
            (r, list(windows(r)))
            for r in rows
            if not r["reason"] and not residual_risk(r) and r["direction"] == d
        ]
        for d in (1, -1)
    ]
    if not all(sides):
        return []
    cost = np.full(tuple(map(len, sides)), 1e6)
    candidates = {}
    for i, j in np.ndindex(cost.shape):
        a, forward = sides[0][i]
        b, reverse = sides[1][j]
        if (
            max_pause_s is not None
            and max(a["start_s"], b["start_s"]) - min(a["end_s"], b["end_s"])
            > max_pause_s
        ):
            continue
        for ta, x, na, u in forward:
            for tb, y, nb, v in reverse:
                gap, ratio = np.linalg.norm(x - y), max(na, nb) / min(na, nb)
                dot = (u[:2] @ v[:2]) / max(
                    1e-9, np.linalg.norm(u[:2]) * np.linalg.norm(v[:2])
                )
                if gap > max_gap or ratio > max_ratio or dot > -0.85:
                    continue
                # Prefer nearby loading conditions first, then temporal proximity.
                score = gap / 3 + (ratio - 1) / 0.5 + 0.25 * min(1, abs(ta - tb) / 5)
                if score < cost[i, j]:
                    cost[i, j] = score
                    candidates[i, j] = {
                        "forward_s": float(ta),
                        "reverse_s": float(tb),
                        "forward_group": a.get("group"),
                        "reverse_group": b.get("group"),
                        "cop_gap_mm": float(gap),
                        "load_factor": float(ratio),
                        "angle_proxy": float(
                            np.tan(0.5 * np.arccos(np.clip(u @ v, -1, 1)))
                        ),
                    }
    return [candidates[k] for k in zip(*linear_sum_assignment(cost)) if k in candidates]


def grouped_pairs(rows, data, pressure, xyz):
    """Match within each bracketed contact only. Each group gets at most one vote."""
    blocks = {}
    for row in rows:
        if not row["reason"] and not residual_risk(row):
            blocks.setdefault(row["group"], []).append(row)
    records, values = [], []
    for key, events in blocks.items():
        group = data["baseline"]["groups"][key]
        forward = sum(r["direction"] == 1 for r in events)
        pairs = []
        value = None
        if group["before_s"] is None or group["after_s"] is None:
            status = "缺少前后基线"
        elif any(b["start_s"] - a["end_s"] > 2.0 for a, b in pairwise(events)):
            # A long pause could hide a release with a nonzero residual.
            # Do not infer the offset from a motionless, possibly loaded hand.
            status = "间隔超过 2 秒且未回零，需复核空载"
        elif forward == 0 or forward == len(events):
            status = "仅单向"
        else:
            pairs = matched_pairs(events, data, pressure, xyz, max_pause_s=2.0)
            if pairs:
                value = float(np.median([p["angle_proxy"] for p in pairs]))
                values.append(value)
                status = "已配对"
            else:
                status = "触点、载荷、剪切或时间不匹配"
        records.append(
            {
                **group,
                "first_s": events[0]["start_s"],
                "last_s": events[-1]["end_s"],
                "forward": forward,
                "reverse": len(events) - forward,
                "status": status,
                "pairs": pairs,
                "angle_proxy": value,
            }
        )
    result = {
        "groups": records,
        "n_groups": len(records),
        "paired_groups": len(values),
        "group_proxy": None,
        "group_loo": None,
        "group_status": "配对组不足",
    }
    if len(values) >= 3:
        errors = []
        for i, record in enumerate(r for r in records if r["angle_proxy"] is not None):
            prediction = float(np.median(np.delete(values, i)))
            record["loo_prediction"] = prediction
            record["loo_error"] = abs(prediction - values[i]) / values[i]
            errors.append(record["loo_error"])
        result["group_proxy"] = float(np.median(values))
        result["group_loo"] = float(np.median(errors))
        result["group_status"] = (
            "组间波动大" if result["group_loo"] > 0.25 else "组间较一致"
        )
    return result
