"""Pre-declared development-only experiments. Whole grasp groups have equal weight within an object."""

from itertools import product

import numpy as np

from .contact_fit import config, errors, grouped, lifted, z_mm
from .grip_drive import aperture, attach, travel
from .kernel import fast


def prior_config(p, c, pad):
    prior = p["prior"]
    return config(c, p["estimated"], prior["friction"], prior["E_Pa"], pad)


def rows(items, pad):
    train = []
    for _, p, clips, _ in items:
        if p["split"] != "fit":
            raise ValueError("不能用验证物体选择驱动参数")
        for c in clips:
            if c.meta["part"] == "fit":
                train.append((c, prior_config(p, c, pad), p["name"]))
    if not train:
        raise ValueError("没有驱动拟合片段")
    return train


def loss_terms(c, track, coeff, q, aperture_mm, g_truth):
    z, force, _ = errors(c, track, coeff)
    valid = np.isfinite(c.observed)
    incorrect = float(
        lifted(np.where(valid, z_mm(track), np.nan)) != lifted(c.observed)
    )
    mask = c.reliable.copy()
    mask[0] = False
    if not mask.any() or not np.isfinite(force):
        raise ValueError("缺少可用接触力")
    peak = abs(np.log1p(track[:, 3:5][mask].max()) - np.log1p(c.load[mask].max()))
    angle = np.mean(abs(q[:, :6] - c.angles["measured"][:, 6:12]))
    return np.array(
        [incorrect, z, force, peak, angle, np.mean(abs(aperture_mm - g_truth))]
    )


def reduce(train, values):
    objs = sorted({row[-1] for row in train})
    scores = []
    for name in objs:
        ix = [i for i, r in enumerate(train) if r[-1] == name]
        scores.append(grouped([train[i][0] for i in ix], [values[i] for i in ix]))
    mean = np.mean(scores, axis=0)
    miss, z, force, peak, joint, gap = mean
    obj = z / 5 + force + peak * 0.5 + joint / 0.1 + gap / 10
    # Minimize failed events first. Aggregate accuracy then breaks ties.
    return {
        "miss": miss,
        "loss": obj,
        "height_mm": z,
        "load_log": force,
        "peak_log": peak,
        "joint_rad": joint,
        "gap_mm": gap,
    }


def select(train, base, choices, drive):
    measured = [
        aperture(c.angles["measured"][:, 6:], c.meta["pair"])[0] for c, _, _ in train
    ]
    log = []
    for choice in choices:
        params = {**base, **choice}
        values = []
        for (c, cfg, _), truth in zip(train, measured, strict=True):
            if drive == "governed":
                attach(c, cfg[3], params)
            q = c.angles[drive][:, 6:]
            gap, d = travel(q, c.free, c.meta["pair"])
            f = params["reserve_N"] + params["gain_ratio"] * params[
                "gain_N_mm"
            ] * np.maximum(0.0, d)
            try:
                params_cfg = cfg.copy()
                if c.pose:
                    params_cfg[-2:] = [params["recession_mm_N"], params["kinetic_drop"]]
                tr = fast(c.time, c.paths[drive], params_cfg, f)
            except ArithmeticError:
                break
            values.append(loss_terms(c, tr, cfg[3], q, gap, truth))
        if len(values) < len(train):
            log.append({"choice": choice, "status": "diverged"})
        else:
            log.append(
                {"choice": choice, "status": "complete", **reduce(train, values)}
            )
    ranked = [r for r in log if r["status"] == "complete"]
    if not ranked:
        raise ValueError("本轮没有稳定的驱动参数")
    best = min(ranked, key=lambda r: (r["miss"], r["loss"]))
    return {**base, **best["choice"]}, log


def search(items, model, gain):
    train = rows(items, model["pad"])
    budgets = [
        {"reserve_N": b, "gain_ratio": g, "recession_mm_N": r, "kinetic_drop": d}
        for b, g, r, d in product(
            [0.5, 1.0],
            [0.75, 1.0, 1.25, 1.5],
            [0, 0.25, 0.6, 1.0, 1.5, 2.0],
            [0.0, 0.15, 0.3],
        )
    ]
    settings, force = select(train, gain, budgets, "measured")
    choices = [
        {"projection": w, "opening": o, "lag_s": lag, "release_gain": release}
        for (w, o), lag, release in product(
            [
                (0, 0),
                (0.25, 0),
                (0.25, 1),
                (0.5, 0),
                (0.5, 1),
                (0.75, 0),
                (0.75, 1),
                (1, 0),
                (1, 1),
            ],
            [0.0, 0.055, 0.14],
            [0.35, 0.12, 0.8],
        )
    ]
    settings, control = select(train, settings, choices, "governed")
    return {
        "selected": settings,
        "force_trials": force,
        "command_trials": control,
        "train": [
            {"group": c.meta["group"], "start": c.meta["start"], "name": name}
            for c, _, name in train
        ],
    }
