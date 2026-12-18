"""Segment physical contact bouts first. Keep zero-lift probes and uncertain slip cues."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.stats import spearmanr, theilslopes

from .compliance import LAYOUT
from .records import read
from .signals import mad


def bouts(mask, t, bridge=0.19):
    """Join brief dropouts but never bridge a recording gap or lose the end frames."""
    ix = np.flatnonzero(mask)
    if not ix.size:
        return []
    gap = np.diff(t) > 2.5 * np.median(np.diff(t))
    split = (np.diff(t[ix]) > bridge) & (np.diff(ix) > 1)
    split |= np.diff(np.r_[0, gap.cumsum()][ix]) > 0
    return [
        slice(int(p[0]), int(p[-1]) + 1)
        for p in np.split(ix, np.flatnonzero(split) + 1)
    ]


def centers(ep):
    if ep.pressure is None:
        return None
    positions = np.array([j["positions_link_m"] for j in read(LAYOUT)]) * 1000
    weights = ep.pressure
    den = weights.sum(axis=2, keepdims=True)
    return np.einsum("tfp,fpc->tfc", weights, positions) / np.where(
        den > 0, den, np.nan
    )


def press_fit(ep, sl, f, hit, finger):
    # Fit the *loading branch* of positive wrist reaction against downward TCP travel.
    # This quantity contains hand, object and support compliance. Never use as E.
    a = sl.start
    ix = np.arange(a, hit + 1)
    ix = ix[~ep.saturated[ix].any(1)]
    if len(ix) < 5:
        return {"reason": "未饱和加载帧不足"}
    z = -ep.z[ix] * 1000
    force = f[ix, 2]
    delta = float(z[-1] - z[0])
    xy = (
        float(np.linalg.norm(ep.xy[ix[-1]] - ep.xy[ix[0]]) * 1000)
        if ep.xy is not None
        else None
    )
    result = {
        "travel_mm": delta,
        "lateral_mm": xy,
        "peak_frame": int(hit),
        "loading_frames": ix.tolist(),
    }
    if delta < 0.8 or force[-1] - force[0] < 1:
        return result | {"reason": "向下行程或力增量不足"}
    if xy is None or xy > max(3.0, delta * 0.75):
        return result | {"reason": "横移较大或缺少轨迹"}
    if np.linalg.norm(ep.rotation[ix[-1]] - ep.rotation[ix[0]]) > 0.16:
        return result | {"reason": "腕姿变化过大"}
    if ep.saturated[a : hit + 1].any():
        return result | {"reason": "加载时触觉饱和"}
    if ep.joints is not None:
        j = [slice(0, 3), slice(3, 6), slice(6, 8), slice(8, 10), slice(10, 12)][finger]
        if np.ptp(ep.joints[ix, j], axis=0).max() > 0.12:
            return result | {"reason": "手指主动弯曲明显"}
    c = float(spearmanr(z, force).statistic)
    if not np.isfinite(c) or c < 0.8:
        return result | {"reason": "力与位移不一致"}
    slope = float(theilslopes(force, z)[0])
    if not (np.isfinite(slope) and slope > 0):
        return result | {"reason": "斜率无效"}
    return result | {
        "stiffness_N_mm": slope,
        "correlation": c,
        "reason": "腕部表观刚度，包含手和支撑物",
    }


def slide_proxy(ep, sl, force, usable, finger, baseline):
    """Signed opposing force / normal, under a *hypothetical* static horizontal surface."""
    ix = np.arange(sl.start, sl.stop)[usable]
    if not baseline or len(ix) < 5:
        return {"reason": "缺空手基线或有效帧不足"}
    x = ep.xy[ix] * 1000
    delta = x[-1] - x[0]
    distance = float(np.linalg.norm(delta))
    if (
        distance < 5
        or distance < 0.7 * np.linalg.norm(np.diff(x, axis=0), axis=1).sum()
    ):
        return {"reason": "净位移不足或发生转向"}
    if (
        np.ptp(ep.z[ix]) * 1000 > max(3, distance / 3)
        or np.max(np.linalg.norm(ep.rotation[ix] - ep.rotation[ix[0]], axis=(1, 2)))
        > 0.12
    ):
        return {"reason": "手腕高度或姿态变化过大"}
    joints = [slice(0, 3), slice(3, 6), slice(6, 8), slice(8, 10), slice(10, 12)][
        finger
    ]
    if ep.joints is None or np.ptp(ep.joints[ix, joints], axis=0).max() > 0.12:
        return {"reason": "指关节未稳定"}
    force = force[ix]
    ratio = -(force[:, :2] @ (delta / distance)) / force[:, 2]
    med = float(np.median(ratio))
    if np.mean(ratio > 0) < 0.7 or mad(ratio) > 0.25 or med < 0.02:
        return {"reason": "反向阻力不稳定"}
    return {
        "apparent_ratio": med,
        "ratio_mad": mad(ratio),
        "frames": ix.tolist(),
        "reason": "假设水平静止表面的阻力比，未确认相对滑动",
    }


def analyze(ep, summary):
    t = ep.t
    rate = summary["rate_hz"]
    n = max(3, round(0.22 * rate))
    force = ep.touch
    z = force[:, :, 2]
    shear = np.linalg.norm(force[:, :, :2], axis=2)
    active = z >= 0.4
    if ep.pressure is not None:
        active |= (z >= 0.2) & (ep.pressure.sum(axis=2) >= 3)
    count = active.sum(1)
    valid = ~ep.saturated.any(1)
    empty = (
        (np.linalg.norm(force, axis=2).max(1) < 0.39)
        & (count == 0)
        & valid
        & (np.linalg.norm(ep.velocity, axis=1) < 0.16)
    )
    cop = centers(ep)
    actions = []
    covered = np.zeros(len(t), bool)
    spans = bouts(count > 0, t, 0.33)
    for part, segment in enumerate(spans):
        first, end = segment.start, segment.stop
        if end - first < n:
            continue
        mask = np.zeros(len(t), bool)
        mask[segment] = True
        base = np.flatnonzero(empty & (t < t[first] - 0.07) & (t >= t[first] - 12))[
            -round(rate * 1.5) :
        ]
        reliable = len(base) >= n and mad(ep.wrench[base, 2]) < 0.55
        bias = np.median(ep.wrench[base], axis=0) if reliable else np.zeros(3)
        f = ep.wrench - bias

        def add(kind, sl, j, part=part, bias=bias, reliable=reliable, **fields):
            ix = np.arange(sl.start, sl.stop)
            covered[ix] = True
            usable = ix[valid[ix] & active[ix, j]]
            ratio = shear[usable, j] / z[usable, j]
            event = dict(
                kind=kind,
                bout=part,
                frame_start=sl.start,
                frame_end=sl.stop - 1,
                start=float(t[sl.start]),
                end=float(t[sl.stop - 1]),
                finger=int(j),
                saturated=int((~valid[ix]).sum()),
                frames=len(ix),
                usable_frames=len(usable),
                wrist_bias_N=bias.tolist() if reliable else None,
                sensor_ratio=float(np.median(ratio)) if len(ratio) else None,
                **fields,
            )
            actions.append(event)
            return event

        # Dual contacts are retained even if there is no elevation, or no empty wrist baseline.
        for grip in bouts(mask & (count >= 2), t, 0.30):
            if grip.stop - grip.start < max(4, round(0.4 * rate)):
                continue
            j = int(np.argmax(np.mean(z[grip], axis=0)))
            e = add("grasp", grip, j, reason="双指或多指接触")
            load = next(
                (
                    i
                    for i, x in enumerate(summary["events"])
                    if grip.start <= x["indices"][len(x["indices"]) // 2] < grip.stop
                ),
                None,
            )
            if load is not None:
                e.update(load_index=load, reason="含稳定抬升")
            # A shear release plus contact-patch shift with continued loading.
            # A cue, not a calibrated slip label. Exclude a simple release.
            if cop is None:
                continue
            for j in range(5):
                cues = []
                for h in range(grip.start + n, grip.stop - n + 1):
                    a, b = slice(h - n, h), slice(h, h + n)
                    w = slice(h - n, h + n)
                    if (
                        not valid[w].all()
                        or (count[w] < 2).any()
                        or z[w, j].min() < 0.7
                    ):
                        continue
                    if not np.isfinite(cop[w, j]).all():
                        continue
                    pre, post = np.median(shear[a, j]), np.median(shear[b, j])
                    drift = np.linalg.norm(
                        np.median(cop[a, j], 0) - np.median(cop[b, j], 0)
                    )
                    normal = np.median(z[b, j]) / np.median(z[a, j])
                    if (
                        pre - post >= max(0.4, 0.23 * pre)
                        and 0.65 < normal < 1.35
                        and drift >= 0.85
                    ):
                        cues.append((h, pre - post, drift))
                for h, drop, shift in sorted(cues, key=lambda c: -c[1]):
                    if any(
                        abs(x["peak_frame"] - h) < 2 * n
                        for x in actions
                        if x["kind"] == "slip"
                    ):
                        continue
                    add(
                        "slip",
                        slice(h - n, h + n),
                        j,
                        peak_frame=h,
                        drop_N=float(drop),
                        cop_mm=float(shift),
                        reason="剪切骤降且压力中心移动，需排除滚动和主动松手",
                    )

        # Search every contact, including short isolated single-finger touches.
        for contact in bouts(mask & (count > 0), t, 0.18):
            if contact.stop - contact.start < n:
                continue
            a, b = contact.start, contact.stop
            j = int(np.argmax(np.mean(z[contact], axis=0)))
            normal = median_filter(f[contact, 2], size=3, mode="nearest")
            peaks, props = find_peaks(
                np.r_[0, normal, 0],
                prominence=1.35,
                height=1.65,
                distance=max(2, round(0.65 * rate)),
            )
            previous = 0
            for peak, base_idx in zip(peaks - 1, props["left_bases"]):
                h = int(peak)
                start = max(0, int(base_idx) - 1, h - round(rate * 1.8), previous)
                start += int(np.argmin(normal[start : h + 1]))
                previous = h + 1
                if h - start < 2 or normal[h] - normal[start] < 1.0:
                    continue
                tail = h + 1
                while (
                    tail < len(normal)
                    and tail < h + rate * 1.5
                    and normal[tail] > 0.45 * normal[h]
                ):
                    tail += 1
                sl = slice(a + start, a + tail)
                finger = int(np.argmax(z[a + h]))
                if not active[a + h, finger]:
                    continue
                fit = press_fit(ep, sl, f, a + h, finger)
                if (count[sl] >= 2).mean() > 0.35 and (fit.get("travel_mm") or 0) < 0.8:
                    continue
                if "stiffness_N_mm" in fit and (count[sl] >= 2).mean() > 0.35:
                    del fit["stiffness_N_mm"]
                    fit["reason"] = "多指接触与支撑反力混合"
                fit["peak_frame"] = a + h
                add("press", sl, finger, peak_N=float(normal[h]), **fit)

            # Motion in the support plane under a positive wrist reaction. A moving
            # object or rolling against the table can give the same signature.
            if ep.xy is not None:
                ix = np.arange(a, b)
                L = np.maximum(ix - n, a)
                R = np.minimum(ix + n, b - 1)
                travel = np.linalg.norm(ep.xy[R] - ep.xy[L], axis=1) * 1000
                moving = (
                    (travel >= 4.0)
                    & (normal >= 1.0)
                    & (count[ix] == 1)
                    & (shear[ix].max(1) > 0.45)
                )
                sel = np.zeros(len(t), bool)
                sel[ix] = moving
                for sl in bouts(sel, t):
                    if sl.stop - sl.start < n:
                        continue
                    x = ep.xy[sl] * 1000
                    span = float(np.linalg.norm(np.ptp(x, axis=0)))
                    if span < 4:
                        continue
                    finger = int(np.argmax(z[sl].mean(0)))
                    usable = valid[sl] & (f[sl, 2] >= 1) & (count[sl] == 1)
                    q = f[sl][usable]
                    ratio = (
                        float(np.median(np.linalg.norm(q[:, :2], axis=1) / q[:, 2]))
                        if reliable and len(q) >= n
                        else None
                    )
                    add(
                        "slide",
                        sl,
                        finger,
                        lateral_mm=span,
                        wrist_ratio=ratio,
                        motion=slide_proxy(
                            ep, sl, f, usable & active[sl, finger], finger, reliable
                        ),
                        reason="单指带载横移，需确认物体静止和接触法向",
                    )
        # Do not silently discard contacts without a recognized action.
        for sl in bouts(mask & (count > 0) & ~covered, t, 0):
            if sl.stop - sl.start >= n:
                add(
                    "touch",
                    sl,
                    int(np.argmax(z[sl].mean(0))),
                    reason="接触证据不足以判断动作",
                )
    specific = np.zeros(len(t), bool)
    for e in actions:
        if e["kind"] != "touch":
            specific[e["frame_start"] : e["frame_end"] + 1] = True
    actions.sort(key=lambda e: e["frame_start"])
    summary.update(
        weak_contact_frames=int(((count > 0) & (z.max(1) < 0.4)).sum()),
        actions=actions,
        contact_frames=int((count > 0).sum()),
        action_frames=int(((count > 0) & specific).sum()),
        covered_frames=int(((count > 0) & covered).sum()),
        lift_frames=len({i for e in summary["events"] for i in e["indices"]}),
        valid_contact_frames=int(((count > 0) & valid).sum()),
    )


def partition(summaries):
    """Never divide one continuous contact between train and check, even for overlapping actions."""
    groups = [s for s in summaries if s["actions"]]
    for s in summaries:
        last = set()
        events = s["actions"]
        if len(groups) > 1:
            if s is groups[-1]:
                last = {e["bout"] for e in events}
        else:
            grasp_ids = {e["bout"] for e in events if e["kind"] == "grasp"}
            for ids in (
                sorted(grasp_ids),
                sorted(
                    {e["bout"] for e in events if e["kind"] in ("press", "slide")}
                    - grasp_ids
                ),
            ):
                if len(ids) > 1:
                    last.add(ids[-1])
        for e in events:
            e["group"] = [s["dataset"], s["episode"], e["bout"]]
            e["partition"] = "check" if e["bout"] in last else "fit"
        for lift in s["events"]:
            mid = lift["indices"][len(lift["indices"]) // 2]
            lift["partition"] = next(
                (
                    e["partition"]
                    for e in events
                    if e["frame_start"] <= mid <= e["frame_end"]
                ),
                "excluded",
            )
    return "last_episode" if len(groups) > 1 else "contact_bout"


def reviewed_contacts(ep, summary, windows):
    """Convert explicit, calibrated sensor windows only. Never pool sliding with onset."""
    from risk_mvp.real.tactile import FINGERS

    accepted = []
    occupied = set()
    for w in windows:
        kind = w["kind"]
        a, b = w["frames"]
        if (
            kind not in ("slip_onset", "slide")
            or type(a) != int
            or type(b) != int
            or not 0 <= a <= b < len(ep.t)
        ):
            raise ValueError(
                "friction_windows 使用 slip_onset 或 slide 和从 0 开始的闭区间帧号"
            )
        ix = np.arange(a, b + 1)
        if len(ix) < (3 if kind == "slide" else 1):
            raise ValueError("滑动窗口至少需要三帧")
        if occupied.intersection(ix):
            raise ValueError("摩擦窗口重叠")
        occupied.update(ix)
        j = FINGERS.index(w["finger"])
        normal = np.array(w["normal_sensor"], float)
        bias = np.array(w["bias_N"], float)
        if (
            normal.shape != (3,)
            or bias.shape != (3,)
            or not np.isfinite(bias).all()
            or not np.isclose(np.linalg.norm(normal), 1, atol=0.001)
        ):
            raise ValueError("接触法向应为传感器系单位向量，零偏应为三维牛顿值")
        if ep.saturated[ix, j].any() or np.any(
            np.diff(ep.t[ix]) > 2.5 / summary["rate_hz"]
        ):
            raise ValueError("摩擦窗口含饱和或丢帧")
        force = ep.touch[ix, j] - bias
        fn = force @ normal
        ft = np.linalg.norm(force - fn[:, None] * normal, axis=1)
        if np.min(fn) < 0.4 or np.median(ft) <= 0:
            raise ValueError("摩擦窗口法向力或切向力不足")
        # A manually confirmed interval must be confined to one segmented physical contact.
        related = [
            e
            for e in summary["actions"]
            if e["frame_start"] <= b and e["frame_end"] >= a
        ]
        if (
            len({e["bout"] for e in related}) != 1
            or min(e["frame_start"] for e in related) > a
            or max(e["frame_end"] for e in related) < b
        ):
            raise ValueError("摩擦窗口未落在单一接触段中")
        # For onset the annotated last frame is the last pre-slip sample.
        take = -1 if kind == "slip_onset" else slice(None)
        accepted.append(
            {
                "window": w,
                "kind": kind,
                "partition": related[0]["partition"],
                "bout": related[0]["bout"],
                "pair_N": [float(np.median(fn[take])), float(np.median(ft[take]))],
            }
        )
    summary["reviewed"] = accepted
