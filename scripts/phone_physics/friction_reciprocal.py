"""Model opposing strokes in 3D, with a common apparent normal per recording."""

from collections import defaultdict

import numpy as np

from .friction_fit import motion_groups
from .friction_windows import half_angle, unit


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def pass_vectors(data, ft, flow, sign):
    """Equal weight per supported video frame, regardless of the tactile read rate."""
    t = data["t"]
    base = data["baseline"]
    for g in motion_groups(ft, flow, data, sign):
        duration = ft[g[-1]] - ft[g[0]]
        if (
            len(g) < 4
            or duration < 0.19
            or sign * flow[g].sum() < 3
            or len(g) < 0.65 * (g[-1] - g[0] + 1)
        ):
            continue
        i, j = np.searchsorted(t, ft[[g[0], g[-1]]])
        region = slice(i, j + 1)
        if (
            base["blocked"][region].any()
            or data["saturated"][region].any()
            or np.diff(t[region]).max(initial=0) > 0.04
            or data["change"][region].sum() < 4
            or np.mean(data["loaded"][region]) < 0.65
        ):
            continue
        if np.median(base["overlap"][region]) >= 0.7 and not any(
            ft[g[-1]] < lo and hi < base["info"]["unloaded"][-1]["start_s"]
            for lo, hi in base["info"]["quiet_s"]
        ):
            continue
        gid = base["group_ids"][i]
        if not gid or not np.all(base["group_ids"][region] == gid):
            continue
        directions = []
        scatter = load = 0.0
        for lag in (0, -1, 1):
            ix = np.searchsorted(t, ft[g + lag])
            ok = data["loaded"][ix] & (base["group_ids"][ix] == gid)
            if ok.sum() < max(3, len(g) * 0.65):
                break
            f = data["f"][ix[ok]]
            vec = f / np.linalg.norm(f, axis=1, keepdims=True)
            u = unit(np.median(vec, 0))
            if lag == 0:
                scatter = float(np.median(np.degrees(np.arccos((vec @ u).clip(-1, 1)))))
                load = float(np.median(np.linalg.norm(f, axis=1)))
            directions.append(u)
        if len(directions) == 3:
            yield (
                int(gid),
                {
                    "time": float(np.mean(ft[g])),
                    "n": len(g),
                    "vectors": np.array(directions),
                    "spread": scatter,
                    "load": load,
                },
            )


def observe(data, ft, flow):
    blocks = defaultdict(dict)
    for sign in (1, -1):
        for gid, s in pass_vectors(data, ft, flow, sign):
            # Longest track per direction, decided before checking force ratios.
            if s["n"] > blocks[gid].get(sign, {}).get("n", 0):
                blocks[gid][sign] = s
    out = []
    for gid, block in sorted(blocks.items()):
        if len(block) != 2:
            continue
        a, b = block[1], block[-1]
        if abs(a["time"] - b["time"]) > 8:
            continue
        mu, early, late = [
            half_angle(u, v) for u, v in zip(a["vectors"], b["vectors"], strict=True)
        ]
        x, y = a["vectors"][0], b["vectors"][0]
        normal = unit(x + y)
        tilt = angle(normal, np.array([0.0, 0.0, 1.0]))
        spread = max(a["spread"], b["spread"])
        change = max(abs(mu - early), abs(mu - late)) / max(mu, 1e-9)
        # Screen only for resolvable direction changes, plausible normals and timing.
        reasons = []
        if angle(x, y) < max(12.0, 2 * spread):
            reasons.append("换向信号弱")
        if tilt > 40 or max(a["load"], b["load"]) > 3 * min(a["load"], b["load"]):
            reasons.append("倾斜或载荷不匹配")
        if change > 0.3:
            reasons.append("时间敏感")
        out.append(
            {
                "group": gid,
                "centers_s": [a["time"], b["time"]],
                "mu": mu,
                "shift": [early, late],
                "forces": [x.tolist(), y.tolist()],
                "normal_tilt_deg": tilt,
                "scatter_deg": spread,
                "loads_N": [a["load"], b["load"]],
                "reject": reasons,
            }
        )
    return out


def frame_basis(pairs):
    n = unit(np.median(pairs[:, 0] + pairs[:, 1], axis=0))
    d = np.median(pairs[:, 0] - pairs[:, 1], axis=0)
    return n, unit(d - (n @ d) * n)


def evaluate(rows, reference):
    clean = [r for r in rows if not r["reject"]]
    values = np.array([r["mu"] for r in clean])
    n = len(clean)
    q = {
        "n": n,
        "total": len(rows),
        "status": "insufficient",
        "mu": float(np.median(values)) if n else None,
    }
    if n < 2:
        return q
    center = q["mu"]
    obs = np.asarray([r["forces"] for r in clean])
    errors = []
    for i in range(n):
        keep = np.arange(n) != i
        normal, tangent = frame_basis(obs[keep])

        def error(coef, normal=normal, tangent=tangent, i=i):
            pred = [unit(normal + coef * tangent), unit(normal - coef * tangent)]
            return np.mean([angle(x, y) for x, y in zip(pred, obs[i], strict=True)])

        mu = np.median(values[keep])
        errors.append(
            [
                abs(mu - values[i]) / values[i],
                abs(mu - center) / center,
                error(mu),
                error(reference),
                error(0.0),
            ]
        )
    err = np.array(errors)
    q.update(
        relative_mad=float(np.median(abs(values - center)) / center),
        median_prediction_error=float(np.median(err[:, 0])),
        max_drop_change=float(err[:, 1].max()),
        median_angle_deg=float(np.median(err[:, 2])),
        reference_angle_deg=float(np.median(err[:, 3])),
        no_shear_angle_deg=float(np.median(err[:, 4])),
        values=values.tolist(),
    )
    if (
        n >= 3
        and q["relative_mad"] <= 0.20
        and q["max_drop_change"] <= 0.20
        and q["median_prediction_error"] <= 0.30
        and q["median_angle_deg"] <= 0.6 * q["no_shear_angle_deg"]
    ):
        q["status"] = "repeat"
    else:
        q["status"] = "limited"
    return q


def reconcile(local, episodes, reference):
    """Keep the local result, test the wider contact model per capture, never pool conflicting directions."""
    checks = []
    for ds, r in episodes:
        index = r["channels"]["index"]
        if "reciprocal" not in index:
            raise ValueError("请用新版摩擦脚本重新计算该批次")
        checks.append(
            {
                "dataset": ds,
                "episode": r["episode"],
                **evaluate(index["reciprocal"], reference),
            }
        )
    out = {
        **local,
        "local_fit": {
            k: v for k, v in local.items() if k not in ("sources", "sensor_ratio_proxy")
        },
        "direction_checks": checks,
        "groups_used": local["matched_blocks"],
        "method": "local",
        "adopt": local["evidence"] == "repeat",
    }
    # Direction evidence must explain held-out forces better than a common
    # direction. Incompatible captures are kept separate even if one has more data.
    valid = [
        q
        for q in checks
        if q["n"] >= 2 and q["median_angle_deg"] <= 0.6 * q["no_shear_angle_deg"]
    ]
    if not valid:
        return out
    candidates = [q["mu"] for q in valid]
    if max(candidates) > 1.5 * min(candidates):
        out.update(
            evidence="conflict",
            adopt=False,
            mu_k_candidate=None,
            method="conflict",
            groups_used=sum(v["n"] for v in valid),
            spread_mad=None,
            observed_range=[min(candidates), max(candidates)],
            max_leave_one_out_change_fraction=None,
        )
        return out
    if out["adopt"]:
        return out
    q = max(valid, key=lambda v: (v["status"] == "repeat", v["n"]))
    level = "direction" if q["status"] == "repeat" else "limited"
    if q["n"] == 2 and q["median_prediction_error"] <= 0.2:
        level = "two"
    out.update(
        method="direction",
        evidence=level,
        groups_used=q["n"],
        mu_k_candidate=q["mu"],
        best_dataset=q["dataset"],
        observed_range=[min(q["values"]), max(q["values"])],
        spread_mad=q["relative_mad"] * q["mu"],
        max_leave_one_out_change_fraction=q["max_drop_change"],
        adopt=level in ("direction", "two")
        and q["median_angle_deg"] < q["reference_angle_deg"],
    )
    return out
