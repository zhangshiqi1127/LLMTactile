"""Reanalyse locked contact groups. Diagnostics do not qualify as lab measurements."""

import numpy as np

from .actions import bouts
from .grip_drive import geometry
from .hand_response import records
from .joint_fit import ACCEPT, grouped, pooled
from .joint_sensors import tracking


def force_axis_audit(folder, physical, events):
    """Compare the SDK Z proxy with a geometry proxy, without selecting on error."""
    selected = [
        r for r in events if r["kind"] in ("onset", "slide") and r["status"] in ACCEPT
    ]
    if not selected:
        return []
    parents, layout = geometry()
    output = []
    for s in records(folder, physical):
        ep = s.ep
        rows = [r for r in selected if r["group"][:2] == [ep.dataset, ep.episode]]
        if not rows:
            continue
        tips = tracking(s, layout, parents)
        pressure = ep.pressure.sum(2)
        z = ep.touch[..., 2]
        active = (z >= 0.4) | ((z >= 0.2) & (pressure >= 3))
        spans = list(bouts(active.any(1), ep.t, 0.33))
        for r in rows:
            j, k = r["finger"], r["sample"]
            start = spans[r["group"][-1]].start
            idle = (
                ~active[:, j]
                & (pressure[:, j] == 0)
                & (ep.t < ep.t[start])
                & (ep.t > ep.t[start] - 12)
            )
            ids = np.flatnonzero(idle)[-20:]
            f = ep.touch[k, j] - (
                np.median(ep.touch[ids, j], 0) if len(ids) >= 4 else 0
            )
            if len(ids) != r["zero_frames"] or not np.allclose(
                [f[2], np.linalg.norm(f[:2])], [r["normal_N"], r["shear_N"]]
            ):
                raise ValueError("无法从原始力复现历史事件")
            # Rotate the pressure-weighted local surface normal into the sensor frame.
            T = tips[j][0][k] @ np.array(layout[j]["sensor_to_link_rotation"])
            n = T.T @ r["normal_world"]
            n /= np.linalg.norm(n)
            fn = float(f @ n)
            ft = float(np.linalg.norm(f - fn * n))
            output.append(
                {
                    "id": r["id"],
                    "group": r["group"],
                    "part": r["part"],
                    "kind": r["kind"],
                    "finger": j,
                    "zero_frames": len(ids),
                    "stereo": r["status"] == "paired",
                    "stable": r.get("stable", False),
                    "angle_deg": float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))),
                    "sdk_ratio": r["ratio"],
                    "projected_normal_N": fn,
                    "projected_ratio": ft / fn if fn >= 0.5 else None,
                }
            )
    if len(output) != len(selected):
        raise ValueError("触觉事件缺少对应记录")
    return output


def strain_budget(row):
    """At equal total shortening, eliminate E and load from the linear FEM.

    Assigning all pad-to-pad motion to the object is an optimistic scenario.
    The local optical stretch and FEM mean stretch are only proxies for one another.
    """
    closing = float(row["gap"][0] - row["gap"][-1])
    if closing <= 0 or row["noise"] <= 0:
        return None
    contrast = []
    for model in row["response"]:
        ratio = np.array(model["transverse"]) / model["closure"]
        contrast.append(float(np.ptp(ratio) * closing))
    return {
        "id": row["id"],
        "group": row["group"],
        "part": row["part"],
        "observed": row["strain"],
        "noise_proxy": row["noise"],
        "swing": contrast[0],
        "other_axis_swing": contrast[1],
        "ratio": contrast[0] / row["noise"],
        "secondary_ratio": contrast[1] / row["noise"],
    }


def closure_study(rows, nu_grid, nu, initial, shipped, calibration):
    """Estimate observable compliance and profile pad/axis ambiguity on fit only."""
    fit = [r for r in rows if r["part"] == "fit"]
    check = [r for r in rows if r["part"] == "check"]
    report = {"fit_groups": len(grouped(fit)), "check_groups": len(grouped(check))}
    if not fit or not initial:
        return report
    e_grid = np.geomspace(1e3, 1e8, 201)
    ix = nu_grid.index(nu)

    def curve(row, pad, axis, E):
        f = np.asarray(row["force"])
        obj = row["response"][axis]["closure"][ix] * 1e5 * f.mean(1)
        total = pad * (f ** (2 / 3)).sum(1) + obj / np.asarray(E)[:, None]
        # Displacements are measured from the first frame, not a fitted check offset.
        residual = total + np.asarray(row["gap"])
        return np.mean(abs(residual[:, 1:] - residual[:, :1]), axis=1)

    scenarios = [(calibration["pad"], 0)] + [
        (p, a) for p in calibration["pad_span"] for a in (0, 1)
    ]
    errors = np.stack(
        [pooled(fit, lambda r, p=p, a=a: curve(r, p, a, e_grid)) for p, a in scenarios]
    )
    winners = e_grid[errors.argmin(1)]
    # Minimax regret in mm. No weights derived from check motions.
    regret = errors - errors.min(axis=1, keepdims=True)
    selected = int(regret.max(axis=0).argmin())
    options = {
        "visual_prior": float(initial),
        "batch": float(shipped),
        "nominal": float(winners[0]),
        "robust": float(e_grid[selected]),
    }
    report.update(
        E_Pa=options,
        pad_axis_fit_range_Pa=[float(winners.min()), float(winners.max())],
        boundary=bool(np.isin(winners, e_grid[[0, -1]]).any()),
        max_fit_regret_mm=float(regret[:, selected].max()),
    )
    if check:
        test = pooled(
            check, lambda r: curve(r, calibration["pad"], 0, list(options.values()))
        )
        report["check_mae_mm"] = dict(zip(options, test.tolist()))
    return report


def analyze(folder, p, joint, cal):
    events = joint["events"]
    if any(len({r["part"] for r in g}) != 1 for g in grouped(events)):
        raise ValueError("接触组跨越拟合与留出")
    events_raw = force_axis_audit(folder, p, events)
    result = {
        "name": p["name"],
        "split": p["split"],
        "base": p["estimated"],
        "sources": p["sources"],
        "friction": joint["friction"],
        "axis_audit": events_raw,
        "counts": joint["counts"],
        "strain": [],
        "promotion": False,
    }
    if (
        joint["base"] != p["estimated"]
        or p["name"] != joint["name"]
        or joint["split"] != p["split"]
    ):
        raise ValueError("资产来源与锁定组不匹配")
    if p["estimated"]["model"] == "fem" and not joint["thin"]:
        rows = [r for r in events if r["kind"] == "squeeze" and "reject" not in r]
        for row in rows:
            if "strain" in row:
                b = strain_budget(row)
                if b:
                    result["strain"].append(b)
        if rows and joint.get("elasticity", {}).get("profiles"):
            e = joint["elasticity"]
            result["nu_band"] = e.get("band_nu")
            result["closure"] = closure_study(
                rows,
                e["profiles"]["grid"],
                p["estimated"]["nu"],
                p["prior"].get("E_Pa"),
                p["estimated"]["E_Pa"],
                cal,
            )
    return result
