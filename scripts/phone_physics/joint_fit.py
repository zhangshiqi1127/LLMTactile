"""Exploratory inverse fits. All losses use equal weight per contact group."""

from collections import defaultdict
import numpy as np

ACCEPT = ("single", "paired")
MODES = ("onset", "slide")


def grouped(rows):
    groups = defaultdict(list)
    for x in rows:
        groups[tuple(x["group"])].append(x)
    return list(groups.values())


def pooled(rows, fun):
    return np.mean(
        [np.mean([fun(r) for r in g], axis=0) for g in grouped(rows)], axis=0
    )


def band(grid, loss, tol):
    region = np.asarray(grid)[loss <= loss.min() + tol]
    return [float(region.min()), float(region.max())]


def robust(x):
    return np.hypot(x, 1) - 1


def joint_mu(train):
    """Profile the other coefficient under mu_s >= mu_k. Missing modes stay absent."""
    grid = np.arange(1, 351) * 0.01
    loss = {}
    for kind in MODES:
        rows = [x for x in train if x["kind"] == kind]
        if rows:
            loss[kind] = pooled(
                rows,
                lambda r: robust(
                    (grid * r["normal_N"] - r["shear_N"])
                    / (0.12 + 0.08 * r["normal_N"])
                ),
            )
    if len(loss) == 2:
        total = loss["onset"][:, None] + loss["slide"][None, :]
        total[grid[:, None] < grid[None, :]] = np.inf
        i, j = np.unravel_index(np.argmin(total), total.shape)
        profile = {"onset": total.min(1), "slide": total.min(0)}
        ids = {"onset": i, "slide": j}
    else:
        profile = loss
        ids = {k: np.argmin(v) for k, v in loss.items()}
    return {
        k: dict(
            value=float(grid[i]),
            band=band(grid, profile[k], 0.25),
            unconstrained=float(grid[np.argmin(loss[k])]),
            boundary=bool(i in (0, len(grid) - 1)),
        )
        for k, i in ids.items()
    }


def friction(events, prior):
    cues = [e for e in events if e["kind"] in MODES and e["zero_frames"] >= 4]
    dev = [e for e in cues if e["part"] == "fit"]
    stages = {
        "force": dev,
        "array": [e for e in dev if e["array"]],
        "fusion": [e for e in dev if e["status"] in ACCEPT],
        "stereo": [e for e in dev if e["status"] == "paired"],
        "timing": [e for e in dev if e.get("stable")],
    }
    estimates = {key: joint_mu(v) for key, v in stages.items()}
    result = {}
    for kind in MODES:
        train = [e for e in stages["fusion"] if e["kind"] == kind]
        test = [
            e
            for e in cues
            if e["kind"] == kind and e["part"] == "check" and e["status"] in ACCEPT
        ]
        candidates = {k: v[kind]["value"] for k, v in estimates.items() if kind in v}
        candidates["prior"] = prior
        errors = (
            {
                k: float(pooled(test, lambda e: abs(e["shear_N"] - mu * e["normal_N"])))
                for k, mu in candidates.items()
            }
            if test
            else {}
        )
        nf, nt = len(grouped(train)), len(grouped(test))
        fit = estimates["fusion"].get(kind)
        r = dict(
            train=nf,
            check=nt,
            errors_N=errors,
            baselines=candidates,
            confidence="missing",
        )
        result[kind] = r
        if not fit:
            continue
        v = fit["value"]
        r.update(fit)
        # Diagnostic perturbation, not a calibrated sensor uncertainty or a CI.
        r["tilt10"] = [
            float(np.tan(np.clip(np.arctan(v) + a * np.pi / 180, 0, 1.56)))
            for a in (-10, 10)
        ]
        ok = (
            nf >= 3
            and nt >= 2
            and not fit["boundary"]
            and fit["band"][1] - fit["band"][0] < 0.35
            and abs(v - fit["unconstrained"]) < 0.1
            and "timing" in candidates
            and abs(candidates["timing"] - v) < 0.15
            and "stereo" in candidates
            and abs(candidates["stereo"] - v) < 0.15
            and errors["fusion"] < 0.9 * errors["prior"]
            and errors["fusion"] <= errors["force"]
        )
        r["confidence"] = "conditional" if ok else "low"
    return result


def elasticity(events, grid, body, calib):
    """Force-gap curves plus lateral strain. Fit a nuisance gap origin per probe."""
    rows = [r for r in events if r["kind"] == "squeeze"]
    if not rows:
        return None
    nu = np.array(grid)
    E = np.unique(np.r_[np.geomspace(1e3, 1e8, 201), body["E_Pa"]])
    q = 1e5 / E
    i0 = grid.index(body["nu"])
    j0 = int(np.searchsorted(E, body["E_Pa"]))
    for r in rows:
        f = np.array(r["force"])
        ratio = r["response"][0]["span_mm"] / r["gap"][0]
        if not 0.70 <= ratio <= 1.30:
            r["reject"] = "span"
        if np.ptp(r["gap"]) > 0.25 * r["gap"][0]:
            r["reject"] = "large_strain"
        if np.mean(np.abs(f[:, 0] - f[:, 1]) / f.sum(1)) > 0.65:
            r["reject"] = "unbalanced"
    train = [r for r in rows if "reject" not in r and r["part"] == "fit"]
    test = [r for r in rows if "reject" not in r and r["part"] == "check"]
    visible = [r for r in train if "strain" in r]
    vischeck = [r for r in test if "strain" in r]
    counts = dict(
        train=len(grouped(train)),
        check=len(grouped(test)),
        vision=len(grouped(visible)),
        vision_check=len(grouped(vischeck)),
    )
    if not train:
        return dict(**counts, confidence_E="missing", confidence_nu="missing")

    def residual(r, pad, axis=0):
        m = r["response"][axis]
        f = np.array(r["force"])
        gap = np.array(r["gap"]) + pad * (f ** (2 / 3)).sum(1)
        load = f.mean(1)
        pred = np.outer(m["closure"], q)[:, :, None] * load
        delta = pred + gap
        return delta - delta.mean(-1, keepdims=True), np.outer(m["transverse"], q) * (
            load[-1] - load[0]
        )

    def surface(pad, axis=0):
        def one(r):
            dx, dy = residual(r, pad, axis)
            axial = robust(dx / 0.35).mean(2)
            lateral = (
                robust((dy - r["strain"]) / r["noise"])
                if "strain" in r
                else np.zeros_like(axial)
            )
            return np.stack([axial, lateral])

        return pooled(train, one)

    pad = calib["pad"]
    axial, lateral = surface(pad)
    total = axial + lateral

    def solve(loss):
        if not visible:
            return i0, int(loss[i0].argmin())
        return np.unravel_index(loss.argmin(), loss.shape)

    i, j = solve(total)
    params = dict(
        fusion=(i, j),
        batch=(i0, j0),
        fixed=(i0, axial[i0].argmin()),
        axial=solve(axial),
    )
    errors = {}
    for k, idx in params.items():
        if test:
            errors[k] = dict(
                gap_mm=float(
                    pooled(test, lambda r: np.abs(residual(r, pad)[0][idx]).mean())
                )
            )
            if vischeck:
                errors[k]["strain"] = float(
                    pooled(
                        vischeck, lambda r: abs(residual(r, pad)[1][idx] - r["strain"])
                    )
                )
    variations = {}
    for name, coef, axis in [
        ("pad_min", calib["pad_span"][0], 0),
        ("pad_max", calib["pad_span"][1], 0),
        ("next_axis", pad, 1),
    ]:
        a, b = solve(surface(coef, axis).sum(0))
        variations[name] = [float(E[b]), float(nu[a])]
    e_band = band(E, total.min(0) if visible else total[i0], 0.20)
    n_band = band(nu, total.min(1), 0.20) if visible else None
    e_ok = (
        counts["train"] >= 3
        and counts["check"] >= 2
        and e_band[1] / e_band[0] < 2
        and 0 < j < len(E) - 1
        and all(0.5 < v[0] / E[j] < 2 for v in variations.values())
        and errors["fusion"]["gap_mm"] < 0.9 * errors["batch"]["gap_mm"]
    )
    n_ok = (
        e_ok
        and counts["vision"] >= 3
        and counts["vision_check"] >= 2
        and n_band[1] - n_band[0] < 0.10
        and 0 < i < len(nu) - 1
        and all(abs(v[1] - nu[i]) < 0.06 for v in variations.values())
        and errors["fusion"]["strain"] < 0.9 * errors["fixed"]["strain"]
    )
    return dict(
        **counts,
        E_Pa=float(E[j]),
        nu=float(nu[i]) if visible else None,
        band_E=e_band,
        band_nu=n_band,
        confidence_E="conditional" if e_ok else "low",
        confidence_nu=("conditional" if n_ok else "low") if visible else "missing",
        perturbations=variations,
        profiles=dict(
            grid=grid, axial=axial.min(1).tolist(), joint=total.min(1).tolist()
        ),
        parameters={k: [float(E[a[1]]), float(nu[a[0]])] for k, a in params.items()},
        errors=errors
    )
