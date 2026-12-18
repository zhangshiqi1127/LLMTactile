"""Conditional command replay. No future forces, pressure or images in the rollout input."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import tempfile
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from .motion import project
from .kernel import checked_effort, unpack
from .contact_fit import config, lifted, z_mm
from .grip_drive import attach, effort


@lru_cache(maxsize=1)
def engine():
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "behavior.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("behavior_kernel.cpp")),
                "-o",
                str(dest),
            ],
            check=True,
        )
        call = ct.CDLL(str(dest)).predict
    call.argtypes = [ct.c_int, ct.c_int] + [
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ] * 6
    call.restype = ct.c_int
    return call


def simulate(t, cloud, cfg, limit):
    t, cloud, cfg = [np.ascontiguousarray(a, dtype=np.float64) for a in (t, cloud, cfg)]
    n = len(t)
    if (
        t.shape != (n,)
        or n < 2
        or np.diff(t).min() <= 0
        or np.diff(t).max() > 1
        or cloud.ndim != 4
        or cloud.shape[:2] != (n, 2)
        or cloud.shape[-1] != 3
        or cloud.shape[2] < 1
        or cfg.shape != (19,)
        or min(cfg[:4]) <= 0
        or not 1e-6 <= cfg[5] <= 0.01
        or not all(np.isfinite(a).all() for a in [cloud, t, cfg])
    ):
        raise ValueError("回放时间或接触配置不合法")
    budget = checked_effort(limit, n)
    if budget.min() < 0:
        raise ValueError("缺少指令驱动力")
    base, shape = unpack(cfg[None])
    y = np.empty((n, 13))
    if (
        engine()(n, cloud.shape[2], t, cloud, base, shape, budget, y)
        or not np.isfinite(y).all()
    ):
        raise ArithmeticError("回放发散")
    return y


@dataclass
class Command:
    time: np.ndarray
    cloud: np.ndarray
    limit: np.ndarray
    cfg: list
    # The inverse stiffness contribution of the object alone at E=1 Pa.
    factor: float

    def settings(self, material, shift=(0, 0)):
        cfg = self.cfg.copy()
        cfg[2] = material["mu"]
        cfg[3] = (self.cfg[3] ** 1.5 + self.factor / material["E_Pa"]) ** (2 / 3)
        cfg[6] += shift[0] * 0.001
        cfg[7] += shift[1] * 0.001
        return cfg


def command(c, prior, m):
    # Controller uses the same nominal geometry/material in every intervention.
    # Only the contact law sees the trial material.
    cfg = config(c, prior, prior["friction"], prior["E_Pa"], m["pad"])
    attach(c, cfg[3], m["drive"])
    budget = effort(c.angles["governed"][:, 6:], c.free, c.meta["pair"], m["drive"])
    factor = (cfg[3] ** 1.5 - m["pad"] ** 1.5) * prior["E_Pa"]
    cfg[3] = m["pad"]
    cfg[-2:] = [m["drive"]["recession_mm_N"], m["drive"]["kinetic_drop"]]
    return Command(c.time, c.paths["governed"], budget, cfg, factor)


def distribution(p):
    p = p.astype(float)
    return p / np.maximum(p.sum(-1, keepdims=True), 1e-12)


def predicted_patch(cloud, y, cfg):
    # Same signed-depth weighting used to place the contact wrench. A geometric
    # pressure proxy, not a calibrated taxel force sensor.
    R = Rotation.from_quat(np.roll(y[:, 5:9], -1, axis=1)).as_matrix()
    r = (cloud - y[:, None, None, :3]) @ R[:, None, :, :]
    a = np.asarray(cfg[8:11])
    g = r / (a * a)
    rho = np.sqrt(np.maximum((r * g).sum(-1), 0))
    depth = (
        (1 - rho) * rho / np.maximum(np.linalg.norm(g, axis=-1), 1e-10)
        + cfg[16]
        - 0.001 * y[:, 11:13, None]
    )
    return distribution(
        np.where((y[:, 3:5, None] > 0.03) & (rho**2 <= 1.55), depth.clip(0), 0)
    )


@dataclass
class Target:
    z: np.ndarray
    force: np.ndarray
    mask: np.ndarray
    pressure: np.ndarray
    gap: np.ndarray
    loading: np.ndarray
    cop_xyz: np.ndarray
    views: dict


def target(c, rec, views):
    # Targets are inaccessible to simulate(). Keep the entire observed horizon
    # for force and pressure, including negative examples following release.
    a = c.meta["start"]
    pair = c.meta["pair"]
    raw = rec.ep.pressure[a : a + len(c.time), pair]
    mask = c.reliable.copy() & (raw.max(-1) < 255)
    mask[0] = False
    if not mask.any():
        raise ValueError("缺少未饱和的力观测")
    cloud = c.paths["measured"]
    w = distribution(raw[0])
    # Use the same two material points throughout the loading ramp.
    pos = np.einsum("ij,tijk->tik", w, cloud)
    gap = 1000 * np.linalg.norm(pos[:, 1] - pos[:, 0], axis=1)
    both = (mask & (c.load >= 0.25) & (raw.sum(-1) > 0)).all(1)
    both[0] = bool((w.sum(-1) > 0.9).all() and c.reliable[0].all())
    loading = np.logical_and.accumulate(both) & (c.time <= 1.2)
    loading[0] = False
    if loading.sum() < 4:
        loading[:] = False
    return Target(
        c.observed,
        c.load,
        mask,
        distribution(raw),
        gap,
        loading,
        cloud[0] * 1000,
        views,
    )


def measure(cmd, obs, y, cfg, trace=False):
    force = y[:, 3:5]
    valid = obs.mask
    w = predicted_patch(cmd.cloud, y, cfg)
    active = valid & (obs.pressure.sum(-1) > 0.9) & (obs.force >= 0.25)
    # Hellinger distance on normalized pressure maps. Missing simulated contact
    # at a real contact receives maximal loss rather than being masked out.
    affinity = np.sqrt(w * obs.pressure).sum(-1)
    distance = np.sqrt(np.maximum(0, 1 - affinity))
    seen = np.isfinite(obs.z)
    z = z_mm(y)
    on = force >= 0.25
    real = obs.force >= 0.25
    # Loaded closure relative to the first observed preload, including the pads.
    # Not a measurement of bulk object strain. Force is always simulated after t0.
    shortening = cfg[3] * (force ** (2 / 3)).sum(1)
    shortening[0] = cfg[3] * np.sum(obs.force[0] ** (2 / 3))
    shortening -= shortening[0]
    closure = obs.gap[0] - obs.gap
    pixels = []
    for cam, delta in obs.views.items():
        xy = project(y[:, :3], cam)[0]
        pixels.append(np.nanmean(np.linalg.norm(xy - xy[0] - delta, axis=1)))
    score = dict(
        path_px=float(np.mean(pixels)) if len(pixels) == 2 else None,
        height_mm=float(abs(z[seen] - obs.z[seen]).mean()),
        force_N=float(np.abs(force - obs.force)[valid].mean()),
        peak_N=float(abs(force[valid].max() - obs.force[valid].max())),
        missed=bool(lifted(obs.z) != lifted(np.where(seen, z, np.nan))),
        contact_error=float((on != real)[valid].mean()),
        patch=float(distance[active].mean()) if active.any() else None,
        closure_mm=(
            float(abs(shortening - closure)[obs.loading].mean())
            if obs.loading.any()
            else None
        ),
    )
    if not trace:
        return score
    matched = active & (w.sum(-1) > 0.9)
    delta = np.einsum("tij,ijk->tik", w - obs.pressure, obs.cop_xyz)
    return dict(
        metrics=score,
        xyz_m=y[:, :3].round(7).tolist(),
        wxyz=y[:, 5:9].round(7).tolist(),
        z=z.round(3).tolist(),
        force=force.round(4).tolist(),
        compression=shortening.round(3).tolist(),
        center_mm=(
            float(np.linalg.norm(delta, axis=2)[matched].mean())
            if matched.any()
            else None
        ),
        peak=float(force[valid].max()),
        pressure=np.rint(255 * w).astype("uint8").tolist(),
    )
