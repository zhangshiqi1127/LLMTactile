"""Offline, per-finger bias audit. A steady force alone cannot establish an unloaded hand."""

from itertools import pairwise

import numpy as np


def quiet_runs(t, force, pressure):
    """Half-open runs of near-zero readings. Do not infer separation from a static load."""
    low = (np.linalg.norm(force, axis=1) <= 0.2) & ((pressure > 0).sum(1) <= 1)
    ids = np.flatnonzero(low)
    if not ids.size:
        return []
    cuts = np.flatnonzero((np.diff(ids) > 1) | (np.diff(t[ids]) > 0.04)) + 1
    return [
        (int(seg[0]), int(seg[-1]) + 1)
        for seg in np.split(ids, cuts)
        if t[seg[-1]] - t[seg[0]] >= 0.20 - 1e-9
    ]


def contact_groups(t, quiet, anchors, blocked, compensated):
    """Group only between sustained returns or verified baselines. Never bridge a gap."""
    separators = np.zeros(len(t), bool)
    for a, b in quiet:
        separators[a:b] = True
    for ix, _, _, stable in anchors:
        if stable:
            separators[ix] = True
    clear = ~(separators | blocked)
    gaps = np.diff(t) > 0.04
    starts = np.flatnonzero(clear & np.r_[True, ~clear[:-1] | gaps])
    ends = np.flatnonzero(clear & np.r_[~clear[1:] | gaps, True])
    ids = np.zeros(len(t), dtype=int)
    groups = {}
    for i, (a, b) in enumerate(zip(starts, ends, strict=True), 1):
        ids[a : b + 1] = i
        before = a > 0 and separators[a - 1] and not gaps[a - 1]
        after = b + 1 < len(t) and separators[b + 1] and not gaps[b]
        groups[i] = {
            "group": i,
            "before_s": float(t[a - 1]) if before else None,
            "after_s": float(t[b + 1]) if after else None,
            "compensated": bool(compensated[a : b + 1].all()),
        }
    return ids, groups


def audit(t, force, raw, unloaded=()):
    """Only explicit off-contact intervals may provide a nonzero correction.

    Estimate offsets on the first half and check the second half separately.
    Never back-propagate a changed terminal offset through earlier contacts.
    """
    p = raw[:, :, 2].astype(float)
    quiet = quiet_runs(t, force, p)
    zero = t <= t[0] + 0.75
    start = np.median(force[zero], axis=0)
    clean = (
        zero.sum() >= 5
        and np.percentile(np.linalg.norm(force[zero], axis=1), 95) <= 0.2
    )
    blocked = np.zeros(len(t), bool)
    compensated = np.zeros(len(t), bool)
    offset = np.broadcast_to(start if clean else np.zeros(3), force.shape).copy()
    pressure = p.copy()
    anchors = []
    report = {
        "quiet_s": [[float(t[a]), float(t[b - 1])] for a, b in quiet],
        "unloaded": [],
        "compensated_s": [],
        "tail_from_s": None,
        "tail_confirmed": False,
    }
    prev = -1.0
    for a, b in unloaded:
        if not (0 <= a < b <= t[-1] + 0.01 and a > prev and b - a >= 0.5):
            raise ValueError("unloaded_s 应按时间递增，不重叠且每段至少 0.5 秒")
        prev = b
        ix = np.flatnonzero((t >= a) & (t <= b))
        if len(ix) < 20 or np.max(np.diff(t[ix])) > 0.04:
            raise ValueError("空载段读数不足或存在采样中断")
        fit, check = np.array_split(ix, 2)
        bias = np.median(force[fit], axis=0)
        ref = np.median(p[fit], axis=0)
        error = np.abs(force[check] - bias)
        stable = bool(
            np.max(np.percentile(abs(force[ix] - bias), 95, axis=0)) <= 0.3 + 1e-6
            and np.max(abs(np.median(force[check], axis=0) - bias)) <= 0.2 + 1e-6
        )
        blocked[ix] = True
        if stable:
            offset[ix] = bias
        report["unloaded"].append(
            {
                "start_s": a,
                "end_s": b,
                "stable": stable,
                "offset_N": bias.tolist(),
                "active_taxels": int((ref > 0).sum()),
                "check_abs_z_median_N": float(np.median(error[:, 2])),
                "check_abs_z_p95_N": float(np.percentile(error[:, 2], 95)),
            }
        )
        anchors.append((ix, bias, ref, stable))

    if not clean:
        if not anchors or anchors[0][0][0] != 0 or not anchors[0][3]:
            raise ValueError("起始读数非零，请核对视频并标出两侧空载区间 unloaded_s")
        # Do not trust a nonzero startup offset beyond the verified interval.
        blocked[:] = True

    for (left, base, ref, ok), (right, end, ref2, ok2) in pairwise(anchors):
        sl = slice(left[-1] + 1, right[0])
        if not (ok and ok2):
            continue
        if not clean and np.linalg.norm(base) <= 0.2 and np.linalg.norm(end) <= 0.2:
            blocked[sl] = False
            offset[sl] = base
            continue
        if max(np.linalg.norm(base), np.linalg.norm(end)) <= 0.3:
            continue
        agreement = np.minimum(ref, ref2).sum() / max(np.maximum(ref, ref2).sum(), 1.0)
        if np.max(abs(base - end)) > 0.2 + 1e-6 or agreement < 0.75:
            # A jump is not gradual drift. Do not interpolate across it.
            continue
        if (
            np.any(force[sl, 2] < base[2] - 0.3 - 1e-6)
            or any(sl.start < b and a < sl.stop for a, b in quiet)
            or np.any(np.diff(t[left[-1] : right[0] + 1]) > 0.04)
        ):
            continue
        blocked[sl] = False
        offset[sl] = base
        compensated[sl] = True
        pressure[sl] = np.maximum(p[sl] - ref, 0)
        report["compensated_s"].append([float(t[left[-1]]), float(t[right[0]])])

    tail = t >= t[-1] - 0.75
    final = np.median(force[tail], axis=0)
    report["final_raw_N"] = final.tolist()
    overlap = np.zeros(len(t))
    # An explicit off-contact check may occur between passes. Stop the
    # quarantine at the next sustained return to zero, never at a brief dip.
    for ix, bias, ref, stable in anchors:
        if np.linalg.norm(bias) <= 0.3:
            continue
        a = max((j for _, j in quiet if j <= ix[0]), default=0)
        b = next((i for i, _ in quiet if i > ix[-1]), len(t))
        blocked[a:b] |= ~compensated[a:b]
        if stable and t[ix[-1]] >= t[-1] - 0.25:
            report["tail_confirmed"] = True
            # A spatial similarity diagnostic, not a fraction of spurious force.
            overlap = np.minimum(p, ref).sum(1) / np.maximum(p.sum(1), 1.0)
            overlap[compensated] = 0
    if np.linalg.norm(final) > 0.3:
        k = quiet[-1][1] if quiet else 0
        if k < len(t):
            report["tail_from_s"] = float(t[k])
            blocked[k:] |= ~compensated[k:]
    runs = np.flatnonzero(np.diff(np.r_[False, blocked, False])).reshape(-1, 2)
    report["excluded_s"] = [[float(t[a]), float(t[b - 1])] for a, b in runs]
    ids, groups = contact_groups(t, quiet, anchors, blocked, compensated)
    return {
        "group_ids": ids,
        "groups": groups,
        "force": force - offset,
        "pressure": pressure,
        "blocked": blocked,
        "overlap": overlap,
        "info": report,
    }
