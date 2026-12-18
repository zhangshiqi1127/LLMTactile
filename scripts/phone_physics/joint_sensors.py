"""Raw XHand observations. No learned weights or use of material priors."""

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from .actions import centers, bouts
from .grip_drive import geometry
from .motion import transforms
from .records import read


def taxels(s):
    ep = s.ep
    names = read(ep.path.parents[2] / "meta/info.json")["features"][
        "observation.state"
    ]["names"]
    lookup = {x: i for i, x in enumerate(names)}
    cols = [
        f"hand_tactile_sensor_{j}.raw_force_{i}.f{k}"
        for j in range(5)
        for i in range(120)
        for k in "xyz"
    ]
    if not set(cols) <= lookup.keys() or ep.arm is None or ep.joints is None:
        raise ValueError("需要五指三轴阵列与同步关节记录")
    col = pq.read_table(ep.path, columns=["observation.state"])[0].combine_chunks()
    q = np.asarray(col.values).reshape(len(col), -1)
    r = q[: len(ep.t), [lookup[x] for x in cols]].reshape(-1, 5, 120, 3).copy()
    for j in (s.summary.get("review") or {}).get("exclude_fingers", []):
        r[:, j] = 0
    if not np.isfinite(r).all() or not np.array_equal(r[..., 2].clip(0), ep.pressure):
        raise ValueError("阵列时间或触点顺序不匹配")
    return r


def tracking(s, layout, parents):
    e = s.ep
    t = e.t + e.hand_lag_s
    arm = np.stack([np.interp(t, e.t, v) for v in e.arm.T], 1)
    return [transforms(np.c_[arm, e.joints], l["link_name"], parents) for l in layout]


def fixed(tip, ct):
    # Median loaded material point in link coordinates. COP motion itself is a separate feature.
    R, b = tip
    return (R @ np.median(ct, axis=0)) * 0.001 + b


def patch_delta(r, n):
    """Redistribution of raw pressure and localized XY vector change, dimensionless."""
    xy = r[:, :, :2].astype(float)
    p = r[:, :, 2].clip(0).astype(float)
    p /= p.sum(1, keepdims=True).clip(1)
    xy *= (p > 0)[..., None]
    diff = lambda x: x[n:].mean(0) - x[:n].mean(0)
    return float(abs(diff(p)).sum() * 0.5), float(
        np.linalg.norm(diff(xy), axis=1).sum()
        / max(np.linalg.norm(xy, axis=2).sum(1).mean(), 1)
    )


def normals(layout):
    """Local surface tangents inferred only from geometry, independent of force."""
    result = []
    for info in layout:
        xyz = np.array(info["positions_link_m"])
        patches = xyz[cKDTree(xyz).query(xyz, 9)[1]]
        n = np.linalg.svd(
            patches - patches.mean(1, keepdims=True), full_matrices=False
        )[2][:, 2]
        axis = np.array(info["sensor_to_link_rotation"])[:, 2]
        result.append(n * np.where((n @ axis)[:, None] >= 0, 1, -1))
    return result


def windows(s, raw, ct, tips, norm):
    e = s.ep
    n = max(3, round(0.20 * s.summary["rate_hz"]))
    z = e.touch[:, :, 2]
    active = (z >= 0.4) | ((z >= 0.2) & (e.pressure.sum(2) >= 3))
    parts = {a["bout"]: a["partition"] for a in s.summary["actions"]}
    for g, span in enumerate(bouts(active.any(1), e.t, 0.33)):
        if g not in parts:
            continue
        for j in np.flatnonzero(active[span].any(0)).tolist():
            rest = (
                (~active[:, j])
                & (e.pressure[:, j].sum(1) == 0)
                & (e.t < e.t[span.start])
                & (e.t > e.t[span.start] - 12)
            )
            idx = np.flatnonzero(rest)[-20:]
            zero = np.median(e.touch[idx, j], 0) if len(idx) >= 4 else np.zeros(3)
            f = e.touch[:, j] - zero
            fn = f[:, 2]
            ft = np.linalg.norm(f[:, :2], axis=1)
            valid = (
                (fn >= 0.5)
                & ~e.saturated[:, j]
                & (e.pressure[:, j].max(1) < 255)
                & ((e.pressure[:, j] > 0).sum(1) >= 3)
            )
            peaks = []
            for h in range(span.start + n, span.stop - n + 1):
                a, b = h - n, h + n - 1
                w = slice(a, b + 1)
                if (
                    not valid[w].all()
                    or np.diff(e.t[w]).max() > 1.7 / s.summary["rate_hz"]
                ):
                    continue
                # All windows stay inside one uninterrupted reviewed contact.
                ds, dx = patch_delta(raw[w, j], n)
                pre, post = np.median([ft[a:h], ft[h : b + 1]], 1)
                norm0, norm1 = np.median([fn[a:h], fn[h : b + 1]], 1)
                cop = ct[w, j]
                drift = float(
                    np.linalg.norm(np.median(cop[:n], 0) - np.median(cop[n:], 0))
                )
                release = pre - post
                onset = (
                    0.7 <= norm1 / norm0 <= 1.30
                    and release >= max(0.32, 0.20 * pre)
                    and pre / norm0 > post / norm1 + 0.08
                )
                # A local peak may precede a kinetic plateau without a large median drop.
                peak = a + int(np.argmax(ft[a:h]))
                transition = (
                    peak >= h - 2
                    and 0.8 <= norm1 / norm0 <= 1.20
                    and ft[peak] - post >= max(0.2, 0.14 * ft[peak])
                    and ft[peak] / fn[peak] > post / norm1 + 0.06
                )
                # A stable shearing plateau, without requiring a wrist translation.
                steady = min(pre, post) >= 0.25 and 0.72 <= norm1 / norm0 <= 1.28
                if not (onset or transition or steady):
                    continue
                array = dx >= 0.20 and (ds >= 0.12 or drift >= 0.65)
                vec = f[w, :2]
                alignment = np.linalg.norm(vec.sum(0)) / max(ft[w].sum(), 0.01)
                ratio = ft[w] / fn[w]
                plateau = (
                    alignment >= 0.85
                    and (np.percentile(ratio, 85) - np.percentile(ratio, 15))
                    <= 0.48 * np.median(ratio) + 0.04
                )
                for kind, ok in (
                    ("onset", onset or transition),
                    ("slide", steady and plateau),
                ):
                    if not ok:
                        continue
                    k = (
                        peak
                        if kind == "onset"
                        else a + int(np.argsort(ratio)[len(ratio) // 2])
                    )
                    path = fixed((tips[j][0][w], tips[j][1][w]), cop)
                    mid = n - 1
                    axis = tips[j][0][k] @ (e.pressure[k, j] @ norm[j])
                    axis /= max(np.linalg.norm(axis), 1e-9)
                    ev = dict(
                        normal_world=axis.tolist(),
                        kind=kind,
                        group=[e.dataset, e.episode, g],
                        part=parts[g],
                        finger=j,
                        frames=[a, a + mid, b],
                        sample=k,
                        cue=(
                            ("drop" if onset else "peak")
                            if kind == "onset"
                            else "plateau"
                        ),
                        drop_N=float(ft[peak] - post),
                        cop_mm=drift,
                        pressure_tv=ds,
                        xy_change=dx,
                        array=bool(array),
                        zero_frames=len(idx),
                        normal_N=float(fn[k]),
                        shear_N=float(ft[k]),
                        ratio=float(ft[k] / fn[k]),
                        tip_mm=float(np.linalg.norm(path[-1] - path[0]) * 1000),
                        track=path[[0, mid, -1]].tolist(),
                        views={},
                    )
                    # Hold object tracks fixed and test an FK time offset in both directions.
                    # Never borrow frames from the next contact, even at episode boundaries.
                    if (
                        array
                        and a > span.start
                        and b + 1 < span.stop
                        and np.diff(e.t[a - 1 : b + 2]).max()
                        <= 1.7 / s.summary["rate_hz"]
                    ):
                        ids = np.array(ev["frames"])
                        ev["_timing"] = [
                            fixed((tips[j][0][ids + d], tips[j][1][ids + d]), cop)
                            for d in (-1, 1)
                        ]
                    if kind == "onset":
                        peaks.append(ev)
                    else:
                        yield ev
            kept = []
            for ev in sorted(peaks, key=lambda x: -x["drop_N"]):
                h = ev["frames"][1]
                if not any(abs(h - i) < 2 * n for i in kept):
                    kept.append(h)
                    yield ev


def observations(s, soft):
    raw = taxels(s)
    parents, layout = geometry()
    tips = tracking(s, layout, parents)
    ct = centers(s.ep)
    events = list(windows(s, raw, ct, tips, normals(layout)))
    if soft:
        names = [l["finger"] for l in layout]
        for a in s.summary["actions"]:
            p = a.get("probe")
            if not p:
                continue
            start = p["frame_start"]
            stop = start + len(p["gap_mm"]) - 1
            w = slice(start, stop + 1)
            pair = [names.index(x) for x in p["fingers"]]
            if np.diff(s.ep.t[w]).max() > 1.7 / s.summary["rate_hz"] or np.any(
                s.ep.pressure[w][:, pair] >= 255
            ):
                continue
            frames = list(range(start, stop, 4)) + [stop]
            if len(frames) == 2:
                frames.insert(1, (start + stop) // 2)
            xyz = []
            sigma = []
            for j in pair:
                xyz.append(fixed((tips[j][0][w], tips[j][1][w]), ct[w, j]))
                pos = np.array(layout[j]["positions_link_m"]) * 1000
                wt = s.ep.pressure[w, j]
                radius2 = ((pos[None] - ct[w, j, None]) ** 2).sum(-1)
                # Second moment of an isotropic planar Gaussian = 2*sigma^2.
                sigma.append(
                    float(np.median(np.sqrt((wt * radius2).sum(1) / wt.sum(1) / 2)))
                )
            if not np.allclose(
                np.linalg.norm(xyz[0] - xyz[1], axis=1) * 1000, p["gap_mm"], atol=0.2
            ):
                raise ValueError("双指间距与回放不符")
            events.append(
                dict(
                    kind="squeeze",
                    group=a["group"],
                    part=a["partition"],
                    frames=frames,
                    pair=pair,
                    track=np.stack(xyz, 1)[np.asarray(frames) - start].tolist(),
                    sigma_mm=sigma,
                    force=p["sensor_z_N"],
                    gap=p["gap_mm"],
                    cop_mm=p["cop_shift_mm"],
                    views={},
                )
            )
    return sorted(events, key=lambda x: x["frames"][0]), raw
