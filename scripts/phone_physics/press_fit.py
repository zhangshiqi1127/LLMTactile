"""Press response at a measured preload, independent of the unknown zero-depth pose."""

import numpy as np
from scipy.optimize import least_squares


def crossing(y, x, level):
    """First upward crossing, never extrapolate a missing load level."""
    ids = np.flatnonzero((y[:-1] < level) & (y[1:] >= level))
    if not len(ids):
        raise ValueError(f"加载未覆盖 {level} N 参考点")
    i = int(ids[0])
    fraction = (level - y[i]) / (y[i + 1] - y[i])
    return x[i] + fraction * (x[i + 1] - x[i]), i + 1


def predict(dx, preload, beta, power):
    return np.maximum(preload ** (1 / power) + beta * dx, 0) ** power


def model(y, x, preload, limit, power):
    """Fit the branch up to the first crossing of the force cap, excluding it."""
    x0, lo = crossing(y, x, preload)
    hi = int(np.flatnonzero(y > limit)[0]) if np.any(y > limit) else len(y)
    dx = x[lo:hi] - x0
    target = y[lo:hi]
    if len(dx) < 3 or dx.max() < 0.25 or np.ptp(target) < 0.5:
        raise ValueError("有效加载点或位移跨度不足")
    beta0 = (target.max() ** (1 / power) - preload ** (1 / power)) / dx.max()
    opt = least_squares(
        lambda b: predict(dx, preload, b[0], power) - target,
        [max(0.01, beta0)],
        bounds=(0, np.inf),
        loss="soft_l1",
        f_scale=0.4,
    )
    if not opt.success or opt.x[0] < 1e-6:
        raise ValueError("无法拟合单调加载")
    return {
        "x0_mm": float(x0),
        "beta": float(opt.x[0]),
        "power": power,
        "preload_N": preload,
        "start": lo,
        "stop": hi,
    }


def modulus(beta, radius, nu):
    """Equal indentation per tip, rigid spherical pads. beta uses mm and N^(2/3)."""
    return float((1000 * beta) ** 1.5 * (1 - nu**2) / ((4 / 3) * np.sqrt(radius).sum()))


def score(model, y, x, n, release):
    lo, hi = model["start"], model["stop"]
    pred = predict(
        x - model["x0_mm"], model["preload_N"], model["beta"], model["power"]
    )
    err = np.abs(pred - y)

    def mae(a):
        return float(a.mean()) if len(a) else None

    model.update(
        fit_mae_N=mae(err[lo:hi]),
        late_mae_N=mae(err[hi:n]),
        release_mae_N=mae(err[n:][release]),
    )
    return pred


def fit(steps, zero, radius, nu, ids, cell_mm2):
    """No material priors in the curve fit. nu only converts the reduced modulus."""
    n = sum(s["phase"] == "load" for s in steps)
    if n < 6 or any(s["phase"] != "load" for s in steps[:n]):
        raise ValueError("缺少单次完整加载")
    w = np.array([s["wrist_N"] for s in steps])
    # Track slow tare drift during free travel. Require a sustained rise and
    # leave the two preceding stops unused to limit precontact contamination.
    high = w[:n, 2] > zero[2] + 1.0
    ids_high = np.flatnonzero(high[1:] & high[:-1])
    if not ids_high.size or ids_high[0] < 4:
        raise ValueError("空行程或加载不足")
    j = int(ids_high[0])
    bias = np.median(w[max(0, j - 7) : j - 2], 0)
    y = w[:, 2] - bias[2]
    arm = np.asarray([s["arm_mm"] for s in steps])
    tip = np.asarray([s["tip_mm"] for s in steps])
    if np.any(np.diff(arm[:n]) <= 0) or np.any(np.diff(arm[n:]) >= 0):
        raise ValueError("实际行程与按压方向不符")
    ya = y[:n]
    if np.any(ya[crossing(ya, arm[:n], 1.0)[1] :] < 0.25):
        raise ValueError("加载期间发生明显卸载，请核对接触")
    lo_xy, _ = crossing(ya, np.c_[arm, tip][:n], 2.0)
    hi_xy, _ = crossing(ya, np.c_[arm, tip][:n], 8.0)
    dx = hi_xy - lo_xy
    if dx.min() < 0.25:
        raise ValueError("2–8 N 位移过小或反向，无法求刚度")
    k = 6.0 / dx
    models = {}
    rel = (arm[n:] >= lo_xy[0]) & (arm[n:] <= arm[n - 1])
    spans = {
        "arm_linear": (arm, 1.0),
        "tip_linear": (tip, 1.0),
        "arm_hertz": (arm, 1.5),
        "tip_hertz": (tip, 1.5),
    }
    for key, (x, power) in spans.items():
        m = model(ya, x[:n], 1.0, 8.0, power)
        models[key] = m
        predictions = score(m, y, x, n, rel)
        for s, v in zip(steps, predictions):
            s[key + "_N"] = float(v)
    m = models["tip_hertz"]
    a, b = m["start"], m["stop"]
    for i, s in enumerate(steps):
        s.update(
            Fz_N=float(y[i]),
            horizontal_N=float(np.linalg.norm(w[i, :2] - bias[:2])),
            split=(
                "release"
                if i >= n
                else "late" if i >= b else "fit" if i >= a else "approach"
            ),
            travel_mm=float(tip[i] - m["x0_mm"]),
        )
    interpolation = interpolation_test(tip[a - 1 : n], ya[a - 1 : n])
    # The tactile alternative is conditional on observed active cells even in
    # the test portion. It cannot be used as a free-running simulation score.
    path = contact_path(
        np.array([s["finger_mm"] for s in steps[:n]]),
        np.array([s["taxels"] for s in steps[:n]])[:, ids],
        cell_mm2,
    )
    area_E = None
    try:
        area = model(ya, path, 1.0, 8.0, 1.0)
    except ValueError:
        pass
    else:
        area["x0_mm2"] = area["x0_mm"]
        prediction = score(area, ya, path, n, np.array([], bool))
        del area["x0_mm"]
        models["array"] = area
        area_E = 1e6 * area["beta"] * (1 - nu**2)
        for s, v in zip(steps[:n], prediction):
            s["array_N"] = float(v)
    e = modulus(m["beta"], radius, nu)
    sens = {}
    for key, base, cap, xx, yy in [
        ("preload_0.75N", 0.75, 8.0, tip, ya),
        ("preload_1.5N", 1.5, 8.0, tip, ya),
        ("cap_5N", 1.0, 5.0, tip, ya),
        ("cap_12N", 1.0, 12.0, tip, ya),
        ("initial_zero", 1.0, 8.0, tip, w[:n, 2] - zero[2]),
        ("arm", 1.0, 8.0, arm, ya),
        ("pad_0.2mm_per_N", 1.0, 8.0, tip[:n] - 0.2 * ya, ya),
    ]:
        try:
            alt = model(yy, xx[:n], base, cap, 1.5)
            sens[key] = modulus(alt["beta"], radius, nu)
        except ValueError:
            sens[key] = None
    for v in (0.2, 0.4, 0.48):
        sens[f"nu_{v}"] = modulus(m["beta"], radius, v)
    if len(radius) > 1:
        sens["one_less_finger"] = modulus(m["beta"], radius[:-1], nu)
    # Hysteresis in the entire hand-object system at matched arm travel.
    hysteresis = None
    if rel.sum() >= 2:
        dy = np.interp(arm[n:][rel], arm[:n], ya) - y[n:][rel]
        hysteresis = float(np.median(dy))
    touch = np.array([s["taxels"] for s in steps]) >= 3
    observed = touch[a:b].mean(0)
    lateral = float(
        np.median(np.array([s["horizontal_N"] for s in steps[a:b]]) / ya[a:b])
    )
    depth = 1.0 / m["beta"] + tip[a:b].max() - m["x0_mm"]
    depth_ratio = float(depth / (1000 * radius.min()))
    issues = ["单周期，缺少独立复测", "指腹柔顺性未标定"]
    if area_E is None:
        issues.append("阵列有效接触覆盖不足")
    elif max(area_E / e, e / area_E) > 1.5:
        issues.append("两种接触假设下的模量差异超过 1.5 倍")
    if depth_ratio > 0.4:
        issues.append("模型推算压深超过有效半径的 40%")
    if np.any(observed[ids] < 0.7):
        issues.append("假定接触指未持续激活")
    if lateral > 0.25:
        issues.append("横向力占比较高")
    if n - b < 3:
        issues.append("后段测试点不足 3 个")
    if np.any(np.delete(touch[:n], ids, axis=1)[a:b]):
        issues.append("拟合时有标注之外的手指接触")
    if np.any(np.delete(touch[:n], ids, axis=1)[b:]):
        issues.append("后段有额外手指接触")
    return {
        "zero_N": float(bias[2]),
        "zero_change_N": float(bias[2] - zero[2]),
        "peak_step_N": float(ya.max()),
        "k_arm_N_mm": float(k[0]),
        "k_tip_N_mm": float(k[1]),
        "displacement_2_8_mm": dx.tolist(),
        "fit_steps": b - a,
        "late_steps": n - b,
        "release_steps": int(rel.sum()),
        "load_steps": n,
        "interpolation": interpolation,
        "area_E_proxy_Pa": area_E,
        "models": models,
        "hysteresis_gap_N": hysteresis,
        "median_lateral_fraction": lateral,
        "active_fraction": observed.tolist(),
        "E_Pa": None,
        "nu": None,
        "nu_assumed": nu,
        "E_proxy_Pa": e,
        "reduced_proxy_Pa": modulus(m["beta"], radius, 0.0),
        "depth_radius_ratio": depth_ratio,
        "sensitivity_E_Pa": sens,
        "issues": issues,
    }


def contact_path(travel_mm, counts, cell_mm2):
    """Integrate sum(2 a_j dδ_j) for a conditional contact-stiffness diagnostic."""
    radii = np.sqrt(np.maximum(counts, 0) * cell_mm2 / np.pi)
    increments = np.sum((radii[1:] + radii[:-1]) * np.diff(travel_mm, axis=0), axis=1)
    return np.cumsum(np.r_[0.0, increments])


def interpolation_test(x, y):
    """Interior steps only. Compare a monotone response table vs a refit Hertz curve."""
    from scipy.optimize import isotonic_regression

    if (
        len(y) < 6
        or np.any(np.diff(x) <= 0)
        or x[-1] - x[1] < 0.25
        or y[-1] - y[1] < 0.5
    ):
        return None

    def curve(v):
        return isotonic_regression(v).x

    rows = []
    # Endpoints and first preload bracket are fixed, never held out.
    for i in range(2, len(x) - 1):
        keep = np.arange(len(x)) != i
        xx, yy = x[keep], y[keep]
        m = model(yy, xx, 1.0, np.inf, 1.5)
        pred = predict(x[i] - m["x0_mm"], 1.0, m["beta"], 1.5)
        rows.append([y[i], np.interp(x[i], xx, curve(yy)), pred])
    errors = np.asarray(rows)
    mae = np.abs(errors[:, 1:] - errors[:, 0, None]).mean(0)
    return {
        "n": len(rows),
        "lookup_mae_N": float(mae[0]),
        "hertz_mae_N": float(mae[1]),
        "loading_table_mm_N": np.c_[x - x[0], curve(y)].tolist(),
        "reference_mm": float(x[0]),
    }
