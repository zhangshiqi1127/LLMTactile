"""Predeclared comparisons and acceptance policy for conditional command replay."""

import numpy as np
from .behavior_model import measure, simulate

# Engineering scales, fixed before the validation phase. Errors are always
# exported in their own units as well, never just as this aggregate.
SCALE = dict(
    height_mm=5.0,
    path_px=4.0,
    force_N=1.0,
    peak_N=4.0,
    contact_error=0.20,
    closure_mm=1.5,
    patch=0.35,
    missed=0.5,
)
KINDS = ("prior", "height", "force", "joint", "robust")
SHIFTS = ((0, 0), (-1.5, 0), (1.5, 0), (0, -1.5), (0, 1.5))


def summarize(values):
    def mean(seq):
        xs = [v for v in seq if v is not None]
        return float(np.mean(xs)) if xs else None

    return {k: mean([v[k] for v in values]) for k in SCALE}


def by_group(rows):
    grouped = {}
    for key, metrics in rows:
        grouped.setdefault(tuple(key), []).append(metrics)
    if not grouped:
        raise ValueError("没有可评分的整组交互")
    return summarize([summarize(x) for x in grouped.values()])


def cost(scores, variant="joint"):
    if variant == "height":
        return scores["height_mm"]
    fields = (
        list(SCALE)
        if variant == "joint"
        else ["height_mm", "path_px", "force_N", "peak_N", "missed"]
    )
    return sum(scores[k] / SCALE[k] for k in fields if scores[k] is not None)


def materials(prior):
    # Friction is the *effective interface* coefficient. Keep measured mass and
    # nu fixed. No estimates fitted by the legacy split enter this proposal set.
    u0, e0 = prior["mu"], prior["E_Pa"]
    for u in sorted(
        {
            u0,
            *[
                float(np.clip(x * u0, 0.10, 2.0))
                for x in (0.5, 0.75, 1.25, 1.6, 2.2, 3)
            ],
        }
    ):
        for e in sorted(
            {
                e0,
                *[
                    float(np.clip(x * e0, 2e3, 1e8))
                    for x in (0.125, 0.25, 0.5, 0.75, 1.5, 2, 4, 8)
                ],
            }
        ):
            yield dict(mu=u, E_Pa=e)


def profile(samples, params, shift):
    rows = []
    for group, cmd, obs in samples:
        cfg = cmd.settings(params, shift)
        y = simulate(cmd.time, cmd.cloud, cfg, cmd.limit)
        rows.append((group, measure(cmd, obs, y, cfg)))
    return by_group(rows)


def penalty(m, prior):
    return 0.15 * float(np.abs(np.log([m[k] / prior[k] for k in ("mu", "E_Pa")])).sum())


def search(train, prior):
    if not train or any(c.meta["part"] != "fit" for c, cmd, obs in train):
        raise ValueError("搜索只能使用拟合组")
    samples = [(c.meta["group"], cmd, obs) for c, cmd, obs in train]
    rows = []
    for m in materials(prior):
        try:
            nominal = profile(samples, m, SHIFTS[0])
        except ArithmeticError:
            rows.append(dict(params=m, unstable=True))
            continue
        rows.append(dict(params=m, metrics=nominal, loss=cost(nominal)))
    valid = [r for r in rows if "metrics" in r]
    base = next((r for r in valid if r["params"] == prior), None)
    if base is None:
        raise ArithmeticError("原参数回放发散")
    chosen = {"prior": base}
    for mode in ("height", "force", "joint"):
        chosen[mode] = min(
            valid, key=lambda r: (cost(r["metrics"], mode), penalty(r["params"], prior))
        )
    # Profile the pose neighborhood of the best regularized hypotheses plus
    # the baseline. A failed offset cannot be dropped from the mean.
    top = sorted(valid, key=lambda r: r["loss"] + penalty(r["params"], prior))[:10]
    for r in valid:
        if r not in top and r not in chosen.values():
            continue
        try:
            stress = [r["metrics"]] + [
                profile(samples, r["params"], s) for s in SHIFTS[1:]
            ]
        except ArithmeticError:
            r["unstable_offset"] = True
            continue
        v = [cost(x) for x in stress]
        r.update(
            stress=stress,
            robust=float(0.5 * np.mean(v) + 0.5 * max(v)) + penalty(r["params"], prior),
        )
    if "robust" not in base:
        raise ArithmeticError("原参数在邻域内发散")
    safe = [
        r
        for r in valid
        if "robust" in r
        and r["metrics"]["missed"] <= base["metrics"]["missed"]
        and all(
            r["metrics"][k] <= base["metrics"][k] + 0.1 * SCALE[k]
            for k in ("height_mm", "force_N", "peak_N")
        )
    ]
    chosen["robust"] = min(safe, key=lambda r: r["robust"])
    near = [r for r in valid if r["loss"] <= chosen["joint"]["loss"] + 0.25]
    ranges = {
        k: [min(r["params"][k] for r in near), max(r["params"][k] for r in near)]
        for k in ("mu", "E_Pa")
    }
    return dict(
        selected={k: r["params"] for k, r in chosen.items()},
        joint_band=ranges,
        groups=[list(g) for g in sorted({tuple(x[0]) for x in samples})],
        trials=rows,
    )


def decision(metrics, stress, quality, ntrain, ntest, native, changed):
    """Validate only the preselected robust pair. Other arms are descriptive."""
    old, new = metrics["prior"], metrics["robust"]
    why = list(quality)
    if not native:
        why.append("未完成 Genesis 核验")
    if not changed:
        why.append("稳健搜索保留原值")
    if cost(new) > 0.95 * cost(old):
        why.append("综合误差改善不足 5%")
    if new["missed"] > old["missed"]:
        why.append("抬升判定退步")
    for key, title in [
        ("height_mm", "高度"),
        ("force_N", "接触力"),
        ("peak_N", "峰值"),
        ("path_px", "图像轨迹"),
        ("contact_error", "接触时序"),
        ("patch", "压力分布"),
        ("closure_mm", "夹压量"),
    ]:
        if old[key] is None:
            why.append(title + "缺测")
        elif new[key] > old[key] + 0.05 * SCALE[key]:
            why.append(title + "退步")
    if not stress or max(stress["robust"]) > max(stress["prior"]):
        why.append("位姿扰动下未通过")
    diagnostic = not why
    if ntrain < 2 or ntest < 2:
        why.append("独立拟合或留出组少于 2")
    return dict(recommend=not why, passes_performance=diagnostic, reasons=why)
