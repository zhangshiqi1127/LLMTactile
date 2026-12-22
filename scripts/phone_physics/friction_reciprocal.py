"""Model opposing strokes in 3D, with a common apparent normal per recording."""

from collections import defaultdict

import numpy as np

from .friction_fit import motion_groups


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def half_angle(a, b):
    # If F± = N± (n ± mu t), normalizing removes unequal loads.
    return float(np.linalg.norm(a - b) / np.linalg.norm(a + b))


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def pass_vectors(data, ft, flow, sign, xyz=None):
    """A median direction, or a projected-travel integral with contact diagnostics."""
    travel = xyz is not None
    # Intermittent contacts are diagnostic only. Keep the original 65% gate for use.
    minimum = 0.50 if travel else 0.65
    t = data["t"]
    base = data["baseline"]
    for g in motion_groups(ft, flow, data, sign):
        duration = ft[g[-1]] - ft[g[0]]
        if (
            len(g) < 4
            or duration < 0.19
            or sign * flow[g].sum() < 3
            or len(g) < minimum * (g[-1] - g[0] + 1)
        ):
            continue
        i, j = np.searchsorted(t, ft[[g[0], g[-1]]])
        region = slice(i, j + 1)
        if (
            base["blocked"][region].any()
            or data["saturated"][region].any()
            or np.diff(t[region]).max(initial=0) > 0.04
            or data["change"][region].sum() < 4
            or np.mean(data["loaded"][region]) < minimum
        ):
            continue
        if np.median(base["overlap"][region]) >= 0.7 and not (
            base["info"]["unloaded"]
            and any(
                ft[g[-1]] < lo and hi < base["info"]["unloaded"][-1]["start_s"]
                for lo, hi in base["info"]["quiet_s"]
            )
        ):
            continue
        gid = base["group_ids"][i]
        if not gid or not np.all(base["group_ids"][region] == gid):
            continue
        directions = []
        extra = {}
        if travel:
            weights = np.abs(flow[g])
            support = [
                len(g) / (g[-1] - g[0] + 1),
                float(np.mean(data["loaded"][region])),
            ]
        scatter = load = 0.0
        for lag in (0, -1, 1):
            ix = np.searchsorted(t, ft[g + lag])
            ok = data["loaded"][ix] & (base["group_ids"][ix] == gid)
            if travel:
                support.append(float(weights[ok].sum() / weights.sum()))
                if ok.sum() < 3 or support[-1] < minimum:
                    break
            elif ok.sum() < max(3, len(g) * 0.65):
                break
            f = data["f"][ix[ok]]
            vec = f / np.linalg.norm(f, axis=1, keepdims=True)
            u = unit(weights[ok] @ f) if travel else unit(np.median(vec, 0))
            if lag == 0:
                scatter = float(np.median(np.degrees(np.arccos((vec @ u).clip(-1, 1)))))
                load = float(np.median(np.linalg.norm(f, axis=1)))
                if travel:
                    p = base["pressure"][ix[ok]]
                    cop = (p @ xyz) / p.sum(axis=1, keepdims=True)
                    # Geometric normal of the undeformed pad is just an alternative
                    # assumption. Retain both ratios without choosing the better one.
                    if data.get("axes") is not None:
                        axis = unit(weights[ok] @ data["axes"][ix[ok]])
                        if axis[2] >= np.cos(np.radians(10)) and axis @ u > 0:
                            extra["surface_ratio"] = float(
                                np.linalg.norm(np.cross(axis, u)) / (axis @ u)
                            )
                    extra.update(
                        travel_px=float(weights.sum() / 2),
                        cop_mm=np.median(cop, axis=0).tolist(),
                        axis_ratio=float(np.linalg.norm(u[:2]) / u[2]),
                    )
            directions.append(u)
        if len(directions) == 3:
            if travel:
                extra["support"] = min(support)
            yield (
                int(gid),
                {
                    **extra,
                    "time": float(np.mean(ft[g])),
                    "n": len(g),
                    "vectors": np.array(directions),
                    "spread": scatter,
                    "load": load,
                },
            )


def collect(data, ft, flow, xyz=None):
    key = "n" if xyz is None else "travel_px"
    blocks = defaultdict(dict)
    for sign in (1, -1):
        for gid, s in pass_vectors(data, ft, flow, sign, xyz):
            # Longest track per direction, decided before checking force ratios.
            if s[key] > blocks[gid].get(sign, {}).get(key, 0):
                blocks[gid][sign] = s
    return blocks


def observe(data, ft, flow):
    return comparisons(collect(data, ft, flow))


def travel_observations(data, ft, flow, xyz):
    blocks = collect(data, ft, flow, xyz)
    strokes = [
        dict(group=gid, sign=sign, **{k: v for k, v in row.items() if k != "vectors"})
        for gid, block in sorted(blocks.items())
        for sign, row in block.items()
    ]
    return {"pairs": comparisons(blocks, travel=True), "strokes": strokes}


def comparisons(blocks, travel=False):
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
        extra = {}
        if travel:
            # Require actual shear reversal here to avoid mixing a one-way drag
            # and a weak return. This test is deliberately stricter for tilt.
            if x[:2] @ y[:2] >= 0:
                reasons.append("传感器剪切未反向")
            extra.update(
                cop_gap_mm=float(np.linalg.norm(np.subtract(a["cop_mm"], b["cop_mm"]))),
                min_support=min(a["support"], b["support"]),
            )
        out.append(
            {
                **extra,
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


def fold_errors(values, obs, reference):
    """Refit both basis vectors and the sliding coefficient without the target group."""
    n = len(values)
    center = np.median(values)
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
    return np.asarray(errors)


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
    err = fold_errors(values, obs, reference)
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
    # This is a sensitivity diagnostic, not an equivalence or significance test.
    q["ranking_sensitive"] = False
    drops = []
    if n >= 4:
        for i in range(n):
            keep = np.arange(n) != i
            sub = fold_errors(values[keep], obs[keep], reference)
            drops.append(float(np.median(sub[:, 2]) - np.median(sub[:, 3])))
        q["delete_one_gap_deg"] = drops
        q["ranking_sensitive"] = min(drops) < 0 < max(drops)
    q["near_tie"] = bool(
        q["status"] == "repeat"
        and q["ranking_sensitive"]
        and abs(center - reference) <= center * q["relative_mad"]
        and abs(q["median_angle_deg"] - q["reference_angle_deg"])
        <= np.median(np.abs(drops))
    )
    return q


def travel_check(index, reference):
    """Also test weighted coefficients on the unchanged median-vector target."""
    travel = index.get("window_fit", {}).get("travel", {})
    pairs = travel.get("pairs", [])
    eligible = {r["group"]: r for r in pairs if not r["reject"]}
    q = evaluate(pairs, reference)
    q["cop_gaps_mm"] = [r["cop_gap_mm"] for r in pairs]
    q["opposed_groups"] = list(eligible)
    q["min_support"] = min((r["min_support"] for r in eligible.values()), default=None)
    q["one_way"] = []
    for sign in (1, -1):
        strokes = [
            s
            for s in travel.get("strokes", [])
            if s["sign"] == sign and s["support"] >= 0.65 and "surface_ratio" in s
        ]
        if len(strokes) >= 3:
            q["one_way"].append(
                {
                    "sign": sign,
                    "groups": [s["group"] for s in strokes],
                    "axis_ratio": float(np.median([s["axis_ratio"] for s in strokes])),
                    "surface_ratio": float(
                        np.median([s["surface_ratio"] for s in strokes])
                    ),
                }
            )
    q["same_target"] = None
    common = [
        r for r in index["reciprocal"] if not r["reject"] and r["group"] in eligible
    ]
    if len(common) >= 3:
        # Keep the original forces on both sides of the comparison. Only training
        # mu changes. Matched groups count once no matter how many usable frames.
        weighted = [dict(r, mu=eligible[r["group"]]["mu"]) for r in common]
        base = evaluate(common, reference)
        compare = evaluate(weighted, reference)
        q["same_target"] = {
            "groups": [r["group"] for r in common],
            "standard_deg": base["median_angle_deg"],
            "weighted_deg": compare["median_angle_deg"],
            "reference_deg": base["reference_angle_deg"],
        }
    return q


def travel_fallback(out, checks):
    """Do not promote intermittent tracks or improvements caused by changing targets."""
    if out["adopt"] or out["evidence"] in ("direction", "two", "conflict"):
        return out
    candidates = [
        (c["dataset"], c["travel"]) for c in checks if c["travel"]["status"] == "repeat"
    ]
    if not candidates:
        return out
    centers = [q["mu"] for _, q in candidates] + [
        c["mu"]
        for c in checks
        if c["n"] >= 2 and c["median_angle_deg"] <= 0.6 * c["no_shear_angle_deg"]
    ]
    if max(centers) > 1.5 * min(centers):
        return out
    ds, q = max(candidates, key=lambda p: (p[1]["min_support"] >= 0.65, p[1]["n"]))
    test = q["same_target"]
    adopt = bool(
        q["min_support"] >= 0.65
        and test
        and len(test["groups"]) == q["n"]
        and test["weighted_deg"] < min(test["standard_deg"], test["reference_deg"])
        and q["median_angle_deg"] < q["reference_angle_deg"]
    )
    out.update(
        method="travel",
        evidence="weighted" if adopt else "exploratory",
        adopt=adopt,
        best_dataset=ds,
        groups_used=q["n"],
        mu_k_candidate=q["mu"],
        observed_range=[min(q["values"]), max(q["values"])],
        spread_mad=q["relative_mad"] * q["mu"],
        max_leave_one_out_change_fraction=q["max_drop_change"],
    )
    return out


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
                "travel": travel_check(index, reference),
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
        return travel_fallback(out, checks)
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
        and not bool(np.isclose(q["mu"], reference, rtol=0, atol=1e-10))
        and (q["median_angle_deg"] < q["reference_angle_deg"] or q["near_tie"]),
        near_tie=q["near_tie"],
    )
    return travel_fallback(out, checks)


def interrupted_check(data, ft, flow, xyz):
    """Secondary diagnostic for light, intermittent returns. Never bridge sensor gaps.

    Extract each sign within contact, then compare non-reused near-neighbours.
    Keep this separate from the full-load, same-contact evidence.
    """
    base = data["baseline"]
    light = {
        **data,
        "loaded": (
            data["loaded"]
            | (
                (data["n"] >= 0.4)
                & (np.linalg.norm(data["f"], axis=1) >= 0.65)
                & ~base["blocked"]
                & ~data["saturated"]
                & ((base["pressure"] > 0).sum(1) >= 3)
            )
        ),
    }
    blocks = collect(light, ft, flow, xyz)
    options = []
    for i, p in blocks.items():
        if 1 not in p:
            continue
        for j, q in blocks.items():
            if -1 not in q or abs(i - j) > 1:
                continue
            a, b = p[1], q[-1]
            dt = abs(a["time"] - b["time"])
            gap = np.linalg.norm(np.subtract(a["cop_mm"], b["cop_mm"]))
            if dt > 3 or gap > 5 or min(a["support"], b["support"]) < 0.6:
                continue
            if i != j:
                t0, t1 = sorted([a["time"], b["time"]])
                sl = slice(*np.searchsorted(data["t"], [t0, t1]))
                if (
                    base["blocked"][sl].any()
                    or np.diff(data["t"][sl]).max(initial=0) > 0.04
                ):
                    continue
            options.append((i != j, dt + gap / 5, i, j))
    used = set()
    rows = []
    for _, _, i, j in sorted(options):
        if i in used or j in used:
            continue
        pair = comparisons({i: {1: blocks[i][1], -1: blocks[j][-1]}}, travel=True)[0]
        pair["groups"] = [i, j]
        rows.append(pair)
        used.update([i, j])
    return rows
