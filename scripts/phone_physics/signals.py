"""Sensor evidence for a quasi-static load model. No object or episode names in the estimator."""

import numpy as np
from scipy.ndimage import binary_closing, find_objects, label, median_filter

G = 9.80665


def runs(mask):
    return [row[0] for row in find_objects(label(mask)[0])]


def mad(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def summarize(ep):
    t, z, force = ep.t, ep.z, ep.wrench[:, 2]
    rate = 1 / np.median(np.diff(t))
    speed = np.linalg.norm(ep.velocity, axis=1)
    touch = ep.touch
    valid = (~ep.saturated).all(axis=1)
    norm = np.linalg.norm(touch, axis=2)
    empty = (norm.max(1) < 0.39) & (speed < 0.16) & valid
    if ep.pressure is not None:
        empty &= ~((touch[:, :, 2] >= 0.2) & (ep.pressure.sum(2) >= 3)).any(1)
    # Use a low-pass velocity test; exclude table impacts and transient loading.
    win = max(3, round(0.4 * rate))
    low = median_filter(force, size=win, mode="nearest")
    still = (speed < 0.125) & (np.abs(force - low) < 0.42) & valid
    contact = (touch[:, :, 2] >= 0.5).sum(1) >= 2
    grips = binary_closing(contact, iterations=max(1, round(0.2 * rate)))
    gap = np.r_[False, np.diff(t) > 2.5 / rate]
    grips[gap] = False
    debug = []
    events = []
    for sl in runs(grips):
        i, j = sl.start, sl.stop
        if j - i < win:
            continue
        start = t[i]
        end = t[j - 1]
        record = {"start": float(start), "end": float(end)}
        debug.append(record)
        touchdown = np.min(z[max(0, i - round(0.8 * rate)) : min(j, i + win)])
        raised = (z - touchdown > 0.006) & (t > start + 0.2) & (t <= end)
        # Restrict bias estimation to earlier, unloaded intervals. Never use future holds.
        candidates = np.flatnonzero(empty & (t < start - 0.08) & (t >= start - 23.0))
        if len(candidates) < win:
            record["reason"] = "缺空手基线"
            continue
        ix = np.flatnonzero(raised & contact & still)
        if len(ix) < win:
            record["reason"] = "缺稳定抬升"
            continue
        dist = np.linalg.norm(
            ep.rotation[candidates] - np.median(ep.rotation[ix], axis=0), axis=(1, 2)
        )
        cost = dist + 0.024 * (start - t[candidates])
        idx = candidates[np.argsort(cost)[: max(win, round(rate * 1.1))]]
        bias = float(np.median(force[idx]))
        if mad(force[idx]) > 0.45:
            record["reason"] = "空手力波动过大"
            continue
        # Keep a grip as the statistical unit. Frames never count as independent grasps.
        ok = np.zeros(len(t), bool)
        ok[ix] = True
        windows = []
        for part in runs(ok):
            for a in range(part.start, part.stop, win):
                b = min(a + win, part.stop)
                if b - a < max(3, win // 2) or mad(force[a:b]) > 0.32:
                    continue
                windows.append(np.arange(a, b))
        if not windows or sum(map(len, windows)) < win:
            record["reason"] = "抬升时间不足"
            continue
        used = np.concatenate(windows)
        loads = np.array([bias - np.median(force[w]) for w in windows])
        total = float(np.median(loads))
        if total <= max(0.10, mad(force[idx])) or mad(loads) > max(0.40, 0.5 * total):
            record["reason"] = "载荷符号或稳定性不符"
            continue
        fingers = touch[used]
        fz = fingers[:, :, 2]
        normal = np.maximum(fz, 0).sum(1)
        ratio = np.linalg.norm(fingers[:, :, :2], axis=2) / np.maximum(0.1, fz)
        active = fz >= 1.0
        record["reason"] = "采用"
        event = {
            "start": float(start),
            "end": float(end),
            "frames": len(used),
            "indices": used.tolist(),
            "frame_start": i,
            "frame_end": j - 1,
            "bias_N": bias,
            "bias_mad_N": mad(force[idx]),
            "bias_indices": sorted(idx.tolist()),
            "load_N": total,
            "load_mad_N": mad(loads),
            "lift_mm": float(1000 * np.median(z[used] - touchdown)),
            "wrist_N": float(np.median(force[used])),
            "normal_proxy_N": float(np.median(normal)),
            "finger_ratio_p75": float(np.percentile(ratio[active], 75))
            if active.any()
            else None,
            "saturation_count": int(ep.saturated[sl].any(1).sum()),
        }
        events.append(event)
    return {
        "dataset": ep.dataset,
        "episode": ep.episode,
        "frames": len(t),
        "rate_hz": float(rate),
        "saturated_frames": int((~valid).sum()),
        "gaps": int(gap.sum()),
        "candidates": debug,
        "events": events,
    }
