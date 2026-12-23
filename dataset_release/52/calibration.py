"""Model transfer checks for the fourth release. No simulator stepping."""

import numpy as np


def slide_review(samples):
    """Keep original group identities. Different estimators on a group are correlated."""
    n = len(samples)
    if not n:
        return None
    raw = np.asarray([s["mu"] for s in samples], float)
    shifts = np.asarray([s["lag_mu"] for s in samples], float)
    if (
        not np.isfinite(raw).all()
        or raw.min() <= 0
        or shifts.shape != (n, 2)
        or not np.isfinite(shifts).all()
        or shifts.min() <= 0
    ):
        raise ValueError("时间偏移读数异常")
    center = np.median(raw)
    gaps = [s["cop_gap_mm"] for s in samples if "cop_gap_mm" in s]
    out = {
        "raw_mu": float(center),
        "lag_medians": np.median(shifts, axis=0).tolist(),
        "cop_gap_median_mm": float(np.median(gaps)) if gaps else None,
        "opposing_xy_count": sum(s.get("opposing_xy", False) for s in samples),
        "xy_checked": sum("opposing_xy" in s for s in samples),
        "adopt": False,
    }
    # Resultant force lies along n ± mu*t. The geometric mean cancels order.
    normal = [
        s["resultant_N"] / np.hypot(1, s["mu"]) for s in samples if s["resultant_N"]
    ]
    if normal:
        out["apparent_normal_N"] = np.percentile(normal, [0, 50, 100]).tolist()
    ids = [i for i, s in enumerate(samples) if "crosscheck" in s]
    out["common_groups"] = len(ids)
    if len(ids) < 5 or 2 * len(ids) < n:
        return out
    both = np.asarray([samples[i]["crosscheck"] for i in ids])
    if both.shape != (len(ids), 2, 3) or not np.isfinite(both).all() or both.min() <= 0:
        raise ValueError("双方法或偏移读数不完整")
    joint = np.median(both, axis=(1, 2))
    # One vote per held-out group, both unshifted targets, no pair from that group
    # contributes to either prediction. The original estimator uses all other groups.
    pred = np.array(
        [
            [np.median(np.delete(raw, i)), np.median(np.delete(joint, j))]
            for j, i in enumerate(ids)
        ]
    )
    loss = np.mean(abs(pred[:, :, None] - both[:, None, :, 0]), axis=0)
    gap = float(np.median([samples[i]["cop_gap_mm"] for i in ids]))
    close = [j for j, i in enumerate(ids) if samples[i]["cop_gap_mm"] <= 3]
    candidate = float(np.median(joint))
    strict = float(np.median(joint[close])) if close else None
    use = (
        gap <= 3
        and len(close) >= 3
        and abs(strict - candidate) <= 0.1 * candidate
        and (loss[1] < loss[0]).all()
        and loss[1].mean() <= 0.9 * loss[0].mean()
        and abs(candidate - center) > 0.01
    )
    out.update(
        adopt=bool(use),
        common_gap_mm=gap,
        paired_median_mu=candidate,
        close_groups=len(close),
        close_median_mu=strict,
        target_order=["direction", "travel"],
        old_mae=loss[0].tolist(),
        new_mae=loss[1].tolist(),
    )
    return out


def height_record(row):
    """Same-load difference to the rigid-plane run, not unloaded thickness."""
    h = []
    for x in row["cycles"]:
        p = x.get("datum")
        travel = dict(x["first_crossing_N_mm"]).get(1.5)
        if p and p["xy_gap_mm"] <= 5 and p["pose_gap_deg"] <= 5 and travel is not None:
            h.append(round(p["initial_clearance_mm"] - travel, 4))
        else:
            h.append(None)
    if not any(v is not None for v in h):
        return None
    return {
        "load_N": 1.5,
        "heights_mm": h,
        "range_mm": float(np.ptp([v for v in h if v is not None]))
        if sum(v is not None for v in h) >= 2
        else None,
    }


def law_review(f, curve, E):
    """Compare the actual published E at identical loads and identical tip correction."""
    if curve["law"] != "linear_corotated" or curve["nu"] != f["nu_assumed"]:
        raise ValueError("有限元材料不同")
    d, fn, bottom, det, _ = np.asarray(curve["curve"]).T
    if (
        not np.isfinite(curve["curve"]).all()
        or not np.isfinite(E)
        or E <= 0
        or not len(fn)
        or d[0] <= 0
        or not (np.diff(d) > 0).all()
        or not (np.diff(fn) > 0).all()
        or fn[0] <= 0
        or not (det > 0.01).all()
        or np.any(abs(fn - bottom) > 0.001 * np.maximum(1.0, fn))
    ):
        raise ValueError("反力或局部体积无效")
    loads, correction, test = (
        np.asarray(f[k]) for k in ["load_N", "hand_mm", "test_mm"]
    )
    if (
        not np.isfinite([loads, correction, test]).all()
        or len(loads) < 2
        or loads[0] <= 0
        or not (np.diff(loads) > 0).all()
    ):
        raise ValueError("按压参照载荷异常")
    covered = loads <= fn[-1] * E / 1e6
    out = {
        "max_solved_N": float(fn[-1] * E / 1e6),
        "max_solved_mm": float(d[-1]),
        "min_volume_ratio": float(det.min()),
        "full": bool(covered.all()),
        "points": int(covered.sum()),
        "required": len(loads),
    }
    if covered.sum() >= 3:

        def predict(y, x):
            disp = np.interp(loads[covered] * 1e6 / E, np.r_[0, y], np.r_[0, x])
            return disp - disp[0] + correction[covered]

        x, y = np.asarray(f["unit_curve_mm_N_per_MPa"]).T
        if loads[covered][-1] * 1e6 / E > y[-1]:
            raise ValueError("原模型不支持此载荷")
        new = predict(fn, d)
        prior = predict(y, x)
        out.update(
            load_N=loads[covered].tolist(),
            check_mm=test[covered].tolist(),
            predicted_mm=new.tolist(),
            mae_mm=float(np.mean(abs(new[1:] - test[covered][1:]))),
            original_law_mae_mm=float(np.mean(abs(prior[1:] - test[covered][1:]))),
        )
    return out


def transfer_material(p, old, source, values):
    """Transfer the apparent strain ratio, preserving the existing object contact compliance."""
    param = p["poisson_ratio"]
    lo, hi = source["nu_span"]
    nu = (lo + hi) / 2
    if not 0 < lo <= hi < 0.5:
        raise ValueError("泊松比范围无效")
    modulus = p["young_modulus_kPa"]
    scale = (
        (1.0 - nu**2) / (1.0 - param["value"] ** 2) if source["hold_reduced"] else 1.0
    )
    old.update(poisson_ratio=param)
    p["poisson_ratio"] = {
        "value": nu,
        "source": source["url"],
        "kind": "class_compression_proxy",
        "assumed_range": [lo, hi],
        "note": source["note"],
    }
    if source["hold_reduced"]:
        old.update(young_modulus_kPa=modulus)
        p["young_modulus_kPa"] = {
            **modulus,
            **{k: modulus[k] * scale for k in ("value", "p05", "p95")},
            "kind": "constant_contact_compliance",
            "note": "以第三版为锚点，保持 E/(1−ν²) 不变。修正整体系数假设，未增加本件实测。",
        }
    values.update(
        nu_transfer={
            **source,
            "original_nu": param["value"],
            "original_E_Pa": modulus["value"] * 1000,
            "E_scale": scale,
        }
    )
