"""Contact-matched reciprocal sliding. Conditional on a common normal and opposite slip."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .friction_fit import MIN_DURATION, MIN_TRAVEL, motion_groups


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def half_angle(a, b):
    # If F± = N± (n ± mu t), normalizing removes unequal loads.
    return float(np.linalg.norm(a - b) / np.linalg.norm(a + b))


def segment(data, frames, a, b, xyz):
    base = data["baseline"]
    t = data["t"]
    i, j = np.searchsorted(t, [frames[a - 1], frames[b + 1]])
    whole = slice(i, j)
    if (
        np.any(base["blocked"][whole])
        or np.any(data["saturated"][whole])
        or np.max(np.diff(t[whole]), initial=0) > 0.04
    ):
        return
    vectors = []
    group = None
    for d in (0, -1, 1):
        start, stop = frames[a + d], frames[b + d]
        ix = np.arange(*np.searchsorted(t, [start, stop]))
        ids = ix[data["valid"][ix]]
        if len(ids) < max(6, 0.8 * len(ix)):
            return
        gs = np.unique(base["group_ids"][ids])
        if len(gs) != 1 or not gs[0]:
            return
        force = data["f"][ids]
        mag = np.linalg.norm(force, axis=1)
        units = force / mag[:, None]
        u = unit(np.median(units, axis=0))
        vectors.append(u)
        if d:
            if int(gs[0]) != group or u @ vectors[0] < 0.985:
                return
            continue
        group = int(gs[0])
        updates = t[ids[data["change"][ids]]]
        if len(updates) < 3 or np.diff(np.r_[start, updates, stop]).max() > 0.14:
            return
        if (
            np.quantile(units @ u, 0.1) < 0.975
            or np.linalg.norm(force[:, :2].sum(0)) < 0.9 * data["ft"][ids].sum()
        ):
            return
        if np.median(base["overlap"][ids]) >= 0.7 and not any(
            stop < lo and hi < base["info"]["unloaded"][-1]["start_s"]
            for lo, hi in base["info"]["quiet_s"]
        ):
            return
        p = base["pressure"][ids]
        cop = (p @ xyz) / p.sum(1, keepdims=True)
        center = np.median(cop, axis=0)
        if np.quantile(np.linalg.norm(cop - center, axis=1), 0.9) > 2.0:
            return
        load = float(np.median(mag))
    return {
        "t": float((frames[a] + frames[b]) / 2),
        "group": group,
        "cop": center,
        "load": load,
        "u": np.array(vectors),
    }


def strokes(data, frames, flow, xyz, sign):
    result = []
    for g in motion_groups(frames, flow, data, sign):
        if (
            len(g) < 5
            or frames[g[-1]] - frames[g[0]] < MIN_DURATION
            or sign * flow[g].sum() / 2 < MIN_TRAVEL
        ):
            continue
        # Keep 4-frame spans in continuous motion, excluding the two endpoints.
        windows = []
        for a in g[1:-1]:
            b = int(np.searchsorted(frames, frames[a] + 0.175))
            if b >= g[-1]:
                break
            m = sign * flow[a : b + 1]
            if (
                not np.all(np.isfinite(m))
                or np.mean(m >= 0.2) < 0.75
                or m.min() <= -0.2
                or m.sum() / 2 < 0.75
            ):
                continue
            w = segment(data, frames, a, b, xyz)
            if w is not None:
                windows.append(w)
        if windows:
            result.append(windows)
    return result


def match(fwd, rev):
    """One vote per non-reused pair of passes, selected without the fitted ratio."""
    cost = np.full((len(fwd), len(rev)), 1e6)
    candidates = {}
    for i, j in np.ndindex(cost.shape):
        for a in fwd[i]:
            for b in rev[j]:
                dt = abs(a["t"] - b["t"])
                gap = float(np.linalg.norm(a["cop"] - b["cop"]))
                ratio = max(a["load"], b["load"]) / min(a["load"], b["load"])
                if dt > 8 or gap > 3 or ratio > 1.5:
                    continue
                x, y = a["u"], b["u"]
                if unit(x[0, :2]) @ unit(y[0, :2]) > -0.8:
                    continue
                same = a["group"] == b["group"]
                score = gap / 3 + 2 * (ratio - 1) + dt / 8 + (0 if same else 4)
                if score >= cost[i, j]:
                    continue
                cost[i, j] = score
                mu, early, late = [half_angle(u, v) for u, v in zip(x, y)]
                candidates[i, j] = {
                    "forward_s": a["t"],
                    "reverse_s": b["t"],
                    "groups": [a["group"], b["group"]],
                    "cop_gap_mm": gap,
                    "load_factor": ratio,
                    "mu": mu,
                    "shift_mu": [early, late],
                    "tilt_deg": float(
                        np.rad2deg(np.arccos(unit(x[0] + y[0])[2].clip(-1, 1)))
                    ),
                }
    return [candidates[k] for k in zip(*linear_sum_assignment(cost)) if k in candidates]


def estimate(data, frames, flow, xyz):
    f, r = [strokes(data, frames, flow, xyz, s) for s in (1, -1)]
    pairs = match(f, r)
    records = [[stroke_record(stroke) for stroke in side] for side in (f, r)]
    return {"pairs": pairs, "strokes": records, "groups": group_reversals(records)}


def stroke_record(stroke):
    # Summarize each pass once including all admissible windows, regardless of duration.
    u = unit(np.median([w["u"][0] for w in stroke], axis=0))
    return {
        "group": stroke[0]["group"],
        "t": float(np.median([w["t"] for w in stroke])),
        "vector": u.tolist(),
        "cop": np.median([w["cop"] for w in stroke], axis=0).tolist(),
        "load": float(np.median([w["load"] for w in stroke])),
        "ratio": float(np.linalg.norm(u[:2]) / u[2]),
    }


def group_reversals(records):
    """A separate diagnostic when the pressure centroid moves across the pad."""
    comparisons = []
    for g in sorted({w["group"] for side in records for w in side}):
        sides = [[w for w in side if w["group"] == g] for side in records]
        if not all(sides):
            continue

        def center(key, sides=sides):
            return [np.median([w[key] for w in s], axis=0) for s in sides]

        a, b = map(unit, center("vector"))
        x, y = center("cop")
        loads = center("load")
        times = center("t")
        cosine = float(unit(a[:2]) @ unit(b[:2]))
        comparisons.append(
            {
                "group": g,
                "gap_mm": float(np.linalg.norm(x - y)),
                "seconds": float(abs(times[1] - times[0])),
                "load_factor": float(max(loads) / min(loads)),
                "cosine": cosine,
                "mu": half_angle(a, b)
                if cosine <= -0.5 and abs(times[1] - times[0]) <= 8
                else None,
            }
        )
    return comparisons
