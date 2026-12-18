"""Two-contact mesh or Hertz compression, with explicit rejection."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.stats import spearmanr

from .records import ROOT, read
from .signals import runs

LAYOUT = ROOT / "ur7e_xhand_sim/generated/tactile_layout.json"


def pad_radius(points):
    # Sphere fitted to the vendor surface. It is an effective curvature only.
    xyz = np.asarray(points)
    center = np.linalg.lstsq(
        np.c_[2 * xyz, np.ones(len(xyz))], np.sum(xyz**2, axis=1), rcond=None
    )[0][:3]
    return float(np.linalg.norm(xyz - center, axis=1).mean())


def contraction(force, radius, nu, E):
    """Total shortening at two opposing contacts, in mm, with rigid pads."""
    return 1000 * np.sum(
        (0.75 * (1 - nu**2) * np.asarray(force) / (E * np.sqrt(radius))) ** (2 / 3),
        axis=-1,
    )


def ramps(ep, event, pair):
    """Find off-lift and delayed compression, without crossing any contact boundary."""
    z = ep.touch[:, pair, 2]
    total = ep.pressure[:, pair].sum(2)
    ok = (z >= 0.2).all(1) & (total >= 2).all(1) & ~ep.saturated.any(1)
    ok[: event["frame_start"]] = False
    ok[event["frame_end"] + 1 :] = False
    for span in runs(ok):
        if span.stop - span.start < 5:
            continue
        v = median_filter(z[span].mean(1), 3, mode="nearest")
        peaks, meta = find_peaks(np.r_[0, v, 0], distance=6, prominence=0.12)
        for h, base in zip(peaks - 1, meta["left_bases"]):
            h = int(h)
            l = max(0, int(base) - 1, h - 24)
            l += int(np.argmin(v[l : h + 1]))
            if h - l >= 4 and v[h] - v[l] >= 0.25:
                yield slice(int(span.start + l), int(span.start + h + 1))
        # Include the complete initial rise if the first local maximum is noisy.
        stop = min(span.stop, int(np.searchsorted(ep.t, event["start"] + 1.2)))
        if stop - span.start >= 7:
            raw = z[span.start : stop].mean(1)
            if np.ptp(raw) >= 1 and np.median(raw[-3:]) - np.median(raw[:3]) >= 0.6:
                yield slice(int(span.start), stop)


def probe_window(ep, kin, layout, pair, sl, object_radius, model):
    points = []
    radii = []
    shifts = []
    for j in pair:
        surface = np.asarray(layout[j]["positions_link_m"])
        weights = ep.pressure[sl, j]
        track = weights @ surface / weights.sum(axis=1, keepdims=True)
        shifts.append(float(np.linalg.norm(track[-1] - track[0]) * 1000))
        # Track a fixed point on each finger, not the moving pressure centroid.
        center = np.median(track, axis=0)
        T = np.array(
            [kin.fingertip(layout[j]["finger"], angle)[0] for angle in ep.joints[sl]]
        )
        points.append(T[:, :3, :3] @ center + T[:, :3, 3])
        radii.append(1 / (1 / object_radius + 1 / pad_radius(surface)))
    gap = 1000 * np.linalg.norm(points[0] - points[1], axis=1)
    force = ep.touch[sl][:, pair, 2]
    if (
        np.ptp(gap) < 0.45
        or np.ptp(gap) > 0.35 * gap.mean()
        or gap[0] - gap[-1] < 0.3
        or max(shifts) > 10
    ):
        return
    rise = float(force[-2:].mean() - force[:2].mean())
    if rise < 0.2:
        return
    corr = float(spearmanr(gap, force.mean(1)).statistic)
    if not np.isfinite(corr) or corr > -0.6:
        return
    p = {
        "frame_start": sl.start,
        "fingers": [layout[j]["finger"] for j in pair],
        "sensor_z_N": force.tolist(),
        "gap_mm": gap.tolist(),
        "spearman": corr,
        "force_rise_N": rise,
        "cop_shift_mm": max(shifts),
    }
    if model:
        rows = model["patches"]
        match = min(
            (r for r in rows if r["radius_mm"] == 7),
            key=lambda r: abs(r["span_mm"] - gap[0]),
        )
        if abs(match["span_mm"] / gap[0] - 1) > 0.6:
            return
        p.update(
            mesh_mm_per_N=match["mm_per_N_at_100kPa"],
            axis=match["axis"],
            span_mm=match["span_mm"],
            patch_range=[
                r["mm_per_N_at_100kPa"] for r in rows if r["axis"] == match["axis"]
            ],
        )
    else:
        p["effective_radius_m"] = radii
    return p


def collect(ep, summary, object_radius, model=None):
    from risk_mvp.real.hand_kinematics import HandKinematics

    if ep.joints is None or ep.pressure is None:
        summary["probe_warning"] = "缺关节角或触觉阵列"
        return
    kin = HandKinematics()
    layout = read(LAYOUT)
    for event in summary["actions"]:
        if event["kind"] != "grasp":
            continue
        candidates = []
        for j in (1, 2):
            pair = [0, j]
            if not all(layout[k]["finger"] in kin.chains for k in pair):
                continue
            for sl in ramps(ep, event, pair):
                p = probe_window(ep, kin, layout, pair, sl, object_radius, model)
                if p:
                    candidates.append(p)
        if candidates:
            event["probe"] = max(
                candidates,
                key=lambda p: (
                    -p["spearman"] * np.sqrt(len(p["gap_mm"])) * p["force_rise_N"]
                ),
            )
        else:
            event["probe_warning"] = "缺连续对指加载，或力与指距不一致"


def probe_residual(probe, nu, E):
    # Unknown initial separation is a nuisance offset for each ramp.
    if "mesh_mm_per_N" in probe:
        shortening = (
            np.mean(probe["sensor_z_N"], axis=1) * probe["mesh_mm_per_N"] * (1e5 / E)
        )
    else:
        shortening = contraction(
            probe["sensor_z_N"], probe["effective_radius_m"], nu, E
        )
    x = shortening + probe["gap_mm"]
    return x - np.mean(x)


def fit_probes(train, check, nu, initial):
    def grouped(rows):
        return [
            dict(e["probe"], group=tuple(e.get("group", [i])))
            for i, e in enumerate(rows)
            if "probe" in e
        ]

    probes = grouped(train)
    tests = grouped(check)
    groups = sorted({r["group"] for r in probes})

    def solve(rows):
        weights = {
            r["group"]: sum(k["group"] == r["group"] for k in rows) for r in rows
        }

        def model(log_e):
            return np.concatenate(
                [
                    probe_residual(r, nu, np.exp(log_e[0]))
                    / np.sqrt(len(r["gap_mm"]) * weights[r["group"]])
                    for r in rows
                ]
            )

        result = least_squares(
            model,
            [np.log(initial if initial is not None else 1e5)],
            bounds=(np.log(1e3), np.log(1e10)),
            loss="soft_l1",
            f_scale=0.075,
        )
        return (
            float(np.exp(result.x[0]))
            if result.success and not result.active_mask[0]
            else None
        )

    estimates = [solve([p]) for p in probes]
    valid = [v for v in estimates if v is not None]
    good = {p["group"] for p, v in zip(probes, estimates) if v is not None}

    def score(rows, E):
        return (
            float(np.mean([np.mean(abs(probe_residual(r, nu, E))) for r in rows]))
            if rows and E
            else None
        )

    candidate = solve(probes) if probes else None
    accepted = (
        len(good) >= 2
        and max(valid) < 4 * min(valid)
        and candidate is not None
        and (initial is None or score(probes, candidate) < score(probes, initial))
    )
    cv = []
    if len(groups) >= 2:
        for g in groups:
            held = solve([p for p in probes if p["group"] != g])
            if held is not None:
                cv.append(score([p for p in probes if p["group"] == g], held))
    cv_score = float(np.mean(cv)) if cv and len(cv) == len(groups) else None
    cv_prior = (
        float(
            np.mean(
                [score([p for p in probes if p["group"] == g], initial) for g in groups]
            )
        )
        if len(groups) >= 2 and initial
        else None
    )
    if len(good) < 2:
        reason = "可用独立加载组不足两组"
    elif max(valid) >= 4 * min(valid):
        reason = "各次夹压的模量相差至少四倍"
    elif not accepted:
        reason = "候选越界或未降低拟合误差"
    elif cv_score is None or (cv_prior is not None and cv_score >= cv_prior):
        accepted = False
        reason = "逐组交叉验证未通过"
    else:
        reason = "多组加载一致并通过逐组交叉验证"
    # Vary only the patch radius. This is model sensitivity, not a confidence interval.
    sensitivity = None
    if probes and all("patch_range" in p for p in probes):
        sensitivity = [
            solve([dict(p, mesh_mm_per_N=p["patch_range"][i]) for p in probes])
            for i in (0, 2)
        ]
    return {
        "patch_E_4_10mm_Pa": sensitivity,
        "leave_one_bout_prior_mm": cv_prior,
        "train_bouts": len(groups),
        "reason": reason,
        "leave_one_bout_gap_mae_mm": cv_score,
        "candidate_Pa": candidate,
        "per_grip_Pa": estimates,
        "accepted": bool(accepted),
        "train_count": len(probes),
        "check_count": len(tests),
        "fit_gap_mae_mm": [score(probes, e) for e in (initial, candidate)],
        "check_gap_mae_mm": [score(tests, e) for e in (initial, candidate)],
    }
