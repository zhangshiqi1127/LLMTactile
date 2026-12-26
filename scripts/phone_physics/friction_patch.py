"""食指往返滑动。按接触位置匹配，整组计票，保留换向弱的诊断。"""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .friction_fit import motion_groups
from .friction_reciprocal import angle, unit


def samples(data, frames, flow, xyz, lag):
    """每帧取约 70 ms 的高频触觉，不跨回零、缺帧、过载或未确认的尾段。"""
    t, base = data["t"], data["baseline"]
    groups = defaultdict(lambda: [[], []])
    for sign in (1, -1):
        for stroke in motion_groups(frames, flow, data, sign):
            if (
                len(stroke) < 4
                or frames[stroke[-1]] - frames[stroke[0]] < 0.19
                or sign * flow[stroke].sum() < 3
            ):
                continue
            for j in stroke:
                if sign * flow[j] < 0.6 or not np.any(abs(stroke - j) == 1):
                    continue
                center = frames[j + lag]
                a, b = np.searchsorted(t, center + np.array([-0.035, 0.035]))
                if b - a < 5 or np.diff(t[a:b]).max() > 0.04:
                    continue
                sl = slice(a, b)
                group = base["group_ids"][a]
                if (
                    not group
                    or group != base["group_ids"][np.searchsorted(t, frames[j])]
                    or not np.all(base["group_ids"][sl] == group)
                    or not data["loaded"][sl].all()
                    or not data["change"][sl].any()
                    or np.any(base["overlap"][sl] >= 0.7)
                ):
                    continue
                pressure = base["pressure"][sl].mean(0)
                cop = pressure @ xyz / pressure.sum()
                force = np.median(data["f"][sl], 0)
                groups[int(group)][int(sign < 0)].append(
                    (float(center), cop, np.linalg.norm(force), unit(force))
                )
    return groups


def match(groups):
    """匹配代价不含剪切方向或目标系数。同一帧最多配一次。"""
    rows = []
    for group, (forward, reverse) in sorted(groups.items()):
        if min(len(forward), len(reverse)) < 3:
            continue
        ta, pa, na, ua = map(np.asarray, zip(*forward))
        tb, pb, nb, ub = map(np.asarray, zip(*reverse))
        distance = np.linalg.norm(pa[:, None] - pb, axis=-1)
        ratio = abs(np.log(na[:, None] / nb))
        dt = abs(ta[:, None] - tb)
        valid = (distance <= 4) & (ratio <= np.log(2.5)) & (dt <= 6)
        cost = np.where(valid, distance + 2 * ratio + 0.1 * dt, 1e5)
        i, j = linear_sum_assignment(cost)
        keep = valid[i, j]
        i, j = i[keep], j[keep]
        if len(i) < 3:
            continue
        u, v = unit(np.median(ua[i], axis=0)), unit(np.median(ub[j], axis=0))
        if angle(unit(u + v), np.array([0.0, 0.0, 1.0])) > 40:
            continue
        rows.append(
            {
                "group": group,
                "frames": len(i),
                "gap_mm": float(np.median(distance[i, j])),
                "centers_s": [float(np.median(ta[i])), float(np.median(tb[j]))],
                "forces": [u.tolist(), v.tolist()],
            }
        )
    return rows


def signed(rows):
    """从其余接触估计换向轴，再测本组在该轴上的有符号变化，避免弱信号取模偏大。"""
    if len(rows) < 2:
        return None
    a, b = np.asarray([r["forces"] for r in rows]).transpose(1, 0, 2)
    diff = a - b
    normal = a + b
    lengths = np.linalg.norm(normal, axis=1)
    if min(lengths) < 1e-8:
        return None
    values = []
    for i, n in enumerate(normal / lengths[:, None]):
        direction = np.median(np.delete(diff, i, axis=0), axis=0)
        tangent = unit(direction - (direction @ n) * n)
        values.append(float(diff[i] @ tangent / lengths[i]))
    return {
        "mu": float(np.median(values)),
        "values": values,
        "agreement": float(np.mean(np.array(values) > 0)),
        "groups": len(values),
    }


def diagnostic(data, frames, flow, primary, xyz):
    patch = match(samples(data, frames, flow, xyz, 0))
    main = signed(patch)
    if not main:
        return {"pairs": patch, "fit": None}
    checks = []
    for signal, lag in [(flow, -1), (flow, 1), (primary, 0)]:
        q = signed(match(samples(data, frames, signal, xyz, lag)))
        checks.append(q)
    return {"pairs": patch, "fit": main, "checks": checks}


def patch_supported(d):
    q = d.get("fit")
    if (
        len(d.get("checks", [])) != 3
        or not q
        or q["groups"] < 5
        or q["agreement"] < 0.8
        or q["mu"] <= 0
    ):
        return False
    x = np.asarray(q["values"])
    # A low-change fit can only be a contact proxy, never upgraded to repeat.
    return np.median(abs(x - q["mu"])) < 0.3 * q["mu"] and all(
        c
        and c["groups"] >= 3
        and c["agreement"] >= 0.75
        and abs(c["mu"] / q["mu"] - 1) <= 0.30
        for c in d["checks"]
    )


def estimate(channel):
    """通用决策不读取材料名或先验。留一验证以接触为单位。"""
    from .friction_reciprocal import evaluate

    pairs = channel["reciprocal"]
    primary = channel["primary_pairs"]
    travel = channel["window_fit"]["travel"]["pairs"]
    patch = channel["contact_patch"]
    clean = [p for p in pairs if not p["reject"]]
    n = len(clean)
    # The reference argument is used only for comparison, never selection.
    check = evaluate(pairs, 1.0)
    mu = check["mu"]
    primary_mu = evaluate(primary, 1.0)["mu"]
    weighted_mu = evaluate(travel, 1.0)["mu"]
    shear = sum(np.dot(*np.asarray(r["forces"])[:, :2]) < 0 for r in clean)
    quality = "insufficient"
    method = "none"
    warnings = []
    supported = patch_supported(patch)
    gaps = [
        x["cop_gap_mm"] for x in travel if any(x["group"] == r["group"] for r in clean)
    ]
    gap = float(np.median(gaps)) if gaps else None
    times = (
        [float(x) for x in np.median([r["shift"] for r in clean], axis=0)] if n else []
    )
    values = [r["mu"] for r in clean]
    selected = None
    if (
        n
        and primary_mu
        and abs(primary_mu / mu - 1) <= 0.2
        and max(abs(x / mu - 1) for x in times) <= 0.2
        and (n >= 2 or shear)
    ):
        selected = mu
        method = "opposing"
        quality = (
            "repeat"
            if check["status"] == "repeat"
            else ("limited" if n >= 2 else "single")
        )
        if n == 1:
            warnings.append("只有一组，无法留一验证")
        elif n == 2:
            warnings.append("只有两组往返")
        elif check["status"] != "repeat":
            warnings.append("组间波动或留一误差较大")
        if n >= 3 and np.ptp(values) > 0.75 * mu:
            warnings.append("不同往返的跨度较大")
        if gap is not None and gap > 5:
            warnings.append("往返接触位置偏移超过 5 mm")
        if np.median([r["normal_tilt_deg"] for r in clean]) > 30:
            warnings.append("接触法向明显倾斜")
        if not shear:
            warnings.append("传感器平面剪切未反向，依赖法向假设")
        if weighted_mu and abs(weighted_mu / mu - 1) > 0.2:
            warnings.append("行程加权结果有差异")
        if (
            patch["fit"]
            and patch["fit"]["groups"] >= 3
            and abs(patch["fit"]["mu"] / mu - 1) > 0.25
        ):
            warnings.append("局部匹配结果有差异")
    if selected is None and supported:
        method = "projected"
        quality = "weak"
        selected = patch["fit"]["mu"]
        values = patch["fit"]["values"]
        warnings.append("整趟换向证据不足，仅作局部有符号投影初值，可能含滚动")
    if selected is None:
        warnings.append("未取得一致的换向信号，保留类比值")
    if channel["summary"]["zero_audit"]["tail_from_s"] is not None:
        warnings.append("尾段残留已隔离")
    if channel["saturated_fraction"] > 0.01:
        warnings.append("已排除饱和读数")
    return {
        "mu": selected,
        "method": method,
        "quality": quality,
        "groups": len(values) if selected else 0,
        "group_values": values if selected else [],
        "range": [min(values), max(values)] if selected else None,
        "valid_pass_pairs": n,
        "total_pass_pairs": len(pairs),
        "reversed_shear": int(shear),
        "median_gap_mm": gap,
        "primary_mu": primary_mu,
        "weighted_mu": weighted_mu,
        "matched": patch["fit"],
        "matched_checks": patch.get("checks", []),
        "shift_mu": times,
        "loo_relative": check.get("median_prediction_error")
        if method == "opposing"
        else None,
        "loo_deg": check.get("median_angle_deg") if method == "opposing" else None,
        "no_shear_deg": check.get("no_shear_angle_deg")
        if method == "opposing"
        else None,
        "saturated_fraction": channel["saturated_fraction"],
        "notes": warnings,
    }


def evidence(report):
    """导出一份汇总记录。采集目录和原始图像只留在本机。"""
    results = []
    for r in report["results"]:
        row = next(
            x for x in report["settings"]["episodes"] if x["episode"] == r["episode"]
        )
        if r["name"] != row["name"]:
            raise ValueError("摩擦条目名称不一致")
        channel = r["channels"]["index"]
        results.append(
            dict(
                **row,
                fit=channel["index_sliding"],
                samples=r["samples"],
                frames=r["frames"],
                hz=r["hz"],
                reused=r["reused"],
                failed_reads=r["failed_reads"],
                max_gap_ms=r["max_gap_ms"],
                zero_audit=channel["summary"]["zero_audit"],
                source_sha256=r["sha256"],
                pairs=channel["reciprocal"],
                patch_pairs=channel["contact_patch"]["pairs"],
            )
        )
    return {
        "dataset": report["dataset"],
        "finger": "index",
        "calibrated": False,
        "hashes": report["hashes"],
        "results": results,
    }
