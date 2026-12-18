"""Offline, per-finger bias audit. A steady force alone cannot establish an unloaded hand."""

from itertools import pairwise

import numpy as np


def last_quiet(t, force, pressure):
    """End of the last sustained near-zero readout, not proof of physical separation."""
    low = (np.linalg.norm(force, axis=1) <= 0.2) & ((pressure > 0).sum(1) <= 1)
    ids = np.flatnonzero(low)
    if not ids.size:
        return 0
    cuts = np.flatnonzero((np.diff(ids) > 1) | (np.diff(t[ids]) > 0.04)) + 1
    for segment in reversed(np.split(ids, cuts)):
        if t[segment[-1]] - t[segment[0]] >= 0.20:
            return int(segment[-1] + 1)
    return 0


def audit(t, force, raw, unloaded=()):
    """Only explicit off-contact intervals may provide a nonzero correction.

    Estimate offsets on the first half and check the second half separately.
    Never back-propagate a changed terminal offset through earlier contacts.
    """
    p = raw[:, :, 2].astype(float)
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
        if np.any(force[sl, 2] < base[2] - 0.3 - 1e-6):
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
        a = last_quiet(t[: ix[0]], force[: ix[0]], p[: ix[0]])
        b = len(t) - last_quiet(
            -t[: ix[-1] : -1], force[: ix[-1] : -1], p[: ix[-1] : -1]
        )
        blocked[a:b] |= ~compensated[a:b]
        if stable and t[ix[-1]] >= t[-1] - 0.25:
            report["tail_confirmed"] = True
            # A spatial similarity diagnostic, not a fraction of spurious force.
            overlap = np.minimum(p, ref).sum(1) / np.maximum(p.sum(1), 1.0)
            overlap[compensated] = 0
    if np.linalg.norm(final) > 0.3:
        k = last_quiet(t, force, p)
        if k < len(t):
            report["tail_from_s"] = float(t[k])
            blocked[k:] |= ~compensated[k:]
    runs = np.flatnonzero(np.diff(np.r_[False, blocked, False])).reshape(-1, 2)
    report["excluded_s"] = [[float(t[a]), float(t[b - 1])] for a, b in runs]
    return {
        "force": force - offset,
        "pressure": pressure,
        "blocked": blocked,
        "overlap": overlap,
        "info": report,
    }
