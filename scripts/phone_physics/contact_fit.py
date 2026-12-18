"""Local, rounded contact model. No material values or camera displacements in pose initialization."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from .compliance import LAYOUT, pad_radius
from .grip_drive import unloaded
from .hand_response import anchored, predict
from .kernel import fast
from .motion import fingers
from .records import read

MODULI = (
    np.array([25, 40, 65, 100, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 7500, 15000])
    * 1e3
)
FRICTION = np.array(
    [
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.55,
        0.65,
        0.8,
        1.0,
        1.25,
        1.5,
        1.8,
    ]
)
OFFSETS = [[0, 0], [3, 0], [-3, 0], [0, 3], [0, -3]]
DT = 0.001
TABLE = 0.2


@dataclass
class Clip:
    meta: dict
    time: np.ndarray
    paths: dict
    angles: dict
    origin: np.ndarray
    nominal: np.ndarray
    load: np.ndarray
    reliable: np.ndarray
    observed: np.ndarray
    probe: dict | None
    tip_radius: float
    patch: float
    free: np.ndarray | None = None
    pose: dict | None = None
    response: tuple = (0.0, 0.0)
    images: dict | None = None


def placement(surface, pressure, force, dims, pad):
    """Fit contact center and local support radius from the first sample alone (mm)."""
    points = surface * 1000
    centroids = []
    for x, w in zip(points, pressure, strict=True):
        centroids.append(w @ x / w.sum() if w.sum() > 0 else x.mean(axis=0))
    xy = np.mean(centroids, axis=0)[:2]
    radius = float(dims[2]) / 2
    deformation = pad * force ** (2 / 3)

    def residual(x):
        center = np.r_[x[:2], 1000 * TABLE + x[2]]
        gaps = np.linalg.norm(points - center, axis=2).min(1) - x[2]
        margins = np.linalg.norm(centroids - center, axis=1) - x[2]
        return np.r_[
            (x[:2] - xy) / 6, (x[2] - radius) / 4, gaps + deformation, margins / 3
        ]

    x0 = np.r_[xy, radius]
    opt = least_squares(
        residual,
        x0,
        bounds=(np.r_[xy - 12, min(dims) * 0.4], np.r_[xy + 12, max(dims) * 0.62]),
    )
    if not opt.success:
        raise ValueError("接触初值配准失败")
    return opt.x * 0.001, x0 * 0.001


def segments(rec, replay, model, geom):
    ep = rec.ep
    lag = ep.hand_lag_s if ep.hand_lag_s is not None else np.zeros_like(ep.t)
    ts = ep.t + lag
    arm = np.array([np.interp(ts, ep.t, q) for q in ep.arm.T]).T
    free = unloaded(rec.cmd, model)
    states = {"measured": ep.joints, **predict(rec, model)}
    if model.get("anchored") is not None:
        # Each prediction uses only its own initial measured state and commands.
        predicted = rec.cmd.copy()
        end = 0
        for window in replay["clips"]:
            if window["group"][:2] != [ep.dataset, ep.episode] or window["skip"]:
                continue
            a = window["start"]
            b = a + window["stop"]
            if a < end:
                raise ValueError("接触窗口重叠")
            predicted[a:b] = anchored(rec.cmd[a:b], ep.joints[a], model["anchored"])
            end = b
        states["anchored"] = predicted
    surfaces = {
        k: fingers(replace(ep, joints=v)) for k, v in states.items() if k != "raw"
    }
    radii = [pad_radius(j["positions_link_m"]) for j in read(LAYOUT)]
    for c in replay["clips"]:
        if c["group"][:2] != [ep.dataset, ep.episode] or c["skip"]:
            continue
        a = c["start"]
        b = a + c["stop"]
        pair = c["pair"]
        cloud = {}
        angles = {}
        for label, tips in surfaces.items():
            xyz = []
            for j in pair:
                (R, p), v = tips[j]
                xyz.append(v @ R[a:b].transpose(0, 2, 1) + p[a:b, None, :])
            cloud[label] = np.ascontiguousarray(np.stack(xyz, axis=1))
            angles[label] = np.c_[arm[a:b], states[label][a:b]]
        load = ep.touch[a:b, pair, 2].clip(0)
        valid = ~ep.saturated[a:b, pair]
        origin, nominal = placement(
            cloud["measured"][0],
            ep.pressure[a, pair],
            load[0],
            geom["dimensions_mm"],
            model["pad"],
        )
        event = next(
            e
            for e in rec.summary["actions"]
            if e["kind"] == "grasp" and e["frame_start"] == a
        )
        # Preserve the stricter replay split even if the original E split differs.
        probe = event.get("probe")
        if probe and probe["frame_start"] + len(probe["gap_mm"]) > b:
            probe = None
        yield Clip(
            c,
            ts[a:b] - ts[a],
            cloud,
            angles,
            origin,
            nominal,
            load,
            valid,
            np.array(c["obs"][: b - a], float),
            probe,
            float(np.mean([radii[j] for j in pair])),
            model["patch"],
            free[a:b],
        )


def combined(pad, E, nu, tip, R):
    """Indentation (mm at 1 N) for two elastic surfaces under local Hertz contact."""
    inv = 1 / tip + 1 / R
    return 1000 * ((pad * 0.001) ** 1.5 + 0.75 * (1 - nu**2) * np.sqrt(inv) / E) ** (
        2 / 3
    )


def config(clip, body, mu, E, pad, nominal=False, shift=(0, 0), step=DT, patch=None):
    x, y, r = clip.nominal if nominal else clip.origin
    coeff = combined(pad, E, body["nu"], clip.tip_radius, r)
    cfg = [
        body["mass_kg"],
        float(r),
        float(mu),
        float(coeff),
        clip.patch if patch is None else patch,
        step,
        float(x + shift[0] * 0.001),
        float(y + shift[1] * 0.001),
    ]

    if clip.pose:
        pose = clip.pose
        xyz = pose["xyz_m"]
        cfg[6:8] = [xyz[0] + shift[0] * 0.001, xyz[1] + shift[1] * 0.001]
        cfg.extend(
            [
                *pose["axes_m"],
                *pose["wxyz"],
                pose["support_mm"] * 0.001,
                pose["skin_m"],
                *clip.response,
            ]
        )
    return cfg


def z_mm(track):
    return (track[:, 2] - track[0, 2]) * 1000


def errors(clip, track, coefficient):
    z = np.nanmean(abs(z_mm(track) - clip.observed))
    # Ignore t0, where the initial center was fitted. Sensor saturation is censored.
    active = clip.reliable[1:]
    force = np.abs(np.log1p(track[1:, 3:5]) - np.log1p(clip.load[1:]))
    load = np.mean(force[active]) if active.any() else np.nan
    gap = np.nan
    if clip.probe:
        force = np.array(clip.probe["sensor_z_N"])
        compression = coefficient * (force ** (2 / 3)).sum(1)
        residual = compression + clip.probe["gap_mm"]
        gap = np.mean(abs(residual - residual.mean()))
    return np.array([z, load, gap])


def grouped(clips, values):
    groups = defaultdict(list)
    for c, x in zip(clips, values, strict=True):
        groups[tuple(c.meta["group"])].append(x)

    def mean(data):
        n = np.sum(np.isfinite(data), axis=0)
        return np.nansum(data, axis=0) / np.where(n > 0, n, np.nan)

    return mean([mean(g) for g in groups.values()])


def lifted(z):
    # A low displacement residual can favor non-grasps. Check continuity too.
    return bool(
        len(z) >= 4
        and (np.convolve(np.array(z) > 10, np.ones(4), mode="valid") == 4).any()
    )


def identify(clips, body, pad, grid_e=MODULI, grid_mu=FRICTION, *, drive=None):
    train = [c for c in clips if c.meta["part"] == "fit"]
    if not train:
        return None
    landscapes = []
    for clip in train:
        limit = None
        if drive is not None:
            from .grip_drive import effort

            limit = effort(
                clip.angles["measured"][:, 6:], clip.free, clip.meta["pair"], drive
            )
        profile = np.full((len(grid_e), len(grid_mu), 4), np.nan)
        for i, e in enumerate(grid_e):
            for j, mu in enumerate(grid_mu):
                conf = config(clip, body, mu, e, pad)
                try:
                    traj = fast(clip.time, clip.paths["measured"], conf, limit)
                except ArithmeticError:
                    continue
                profile[i, j, :3] = errors(clip, traj, conf[3])
                seen = np.isfinite(clip.observed)
                profile[i, j, 3] = float(
                    lifted(clip.observed) != lifted(np.where(seen, z_mm(traj), np.nan))
                )
        landscapes.append(profile)
    zz, ff, gg, miss = grouped(train, landscapes).transpose(2, 0, 1)
    # A divergent fit may not quietly discard an inconvenient training clip.
    valid = np.isfinite(np.array(landscapes)[:, :, :, 0]).all(0)
    loss = np.where(
        valid, zz / 5 + np.nan_to_num(ff) + np.nan_to_num(gg) / 0.35 + 2 * miss, np.inf
    )
    if not np.isfinite(loss).any():
        raise ArithmeticError("没有收敛的候选")
    i, j = np.unravel_index(np.argmin(loss), loss.shape)
    ie, im = np.where(loss <= loss[i, j] + 0.25)

    def band(grid, k):
        return [float(grid[min(k)]), float(grid[max(k)])]

    def cells(x):
        return [
            [round(float(v), 6) if np.isfinite(v) else None for v in row] for row in x
        ]

    return {
        "E_Pa": float(grid_e[i]),
        "mu": float(grid_mu[j]),
        "train_groups": len({tuple(c.meta["group"]) for c in train}),
        "n_probes": sum(c.probe is not None for c in train),
        "mu_range": band(grid_mu, im),
        "E_range": band(grid_e, ie),
        "boundary": bool(
            min(ie) == 0
            or max(ie) == len(grid_e) - 1
            or min(im) == 0
            or max(im) == len(grid_mu) - 1
        ),
        "grid_e": grid_e.tolist(),
        "grid_mu": grid_mu.tolist(),
        "objective": cells(loss),
        "miss_rate": cells(miss),
        "height_mae_mm": cells(zz),
        "load_log_mae": cells(ff),
        "gap_mae_mm": cells(gg),
    }
