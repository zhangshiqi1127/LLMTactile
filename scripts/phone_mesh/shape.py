"""A direct profile and a regularized star-shaped surface fitted to training views."""

import json

import numpy as np
from registration import scene, support
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull


# Longitude is periodic. v runs from the stem to the calyx.
def direction(u, v):
    a, b = 2 * np.pi * u, np.pi * v
    return np.stack((np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)), axis=-1)


def uv_of(x):
    return np.arctan2(x[:, 1], x[:, 0]) / (2 * np.pi) % 1, np.arctan2(
        np.linalg.norm(x[:, :2], axis=1), x[:, 2]
    ) / np.pi


def prior(v):
    # Hand-authored profile in units of the approximate equatorial radius.
    angles = [
        0,
        5,
        12,
        18,
        26,
        35,
        45,
        60,
        75,
        90,
        105,
        120,
        135,
        150,
        160,
        168,
        175,
        180,
    ]
    radii = [
        0.48,
        0.54,
        0.70,
        0.82,
        0.93,
        0.99,
        1.02,
        1.026,
        1.015,
        1.0,
        0.985,
        0.99,
        1.0,
        0.99,
        0.92,
        0.8,
        0.71,
        0.67,
    ]
    return PchipInterpolator(angles, radii)(v * 180)


def grid(w, h):
    return tuple(x.ravel() for x in np.meshgrid(np.arange(w) / w, np.linspace(0, 1, h)))


def cubic(t):
    t = t[:, None]
    i = np.floor(t).astype(int)
    f = t - i
    weights = (
        np.hstack(
            (
                (1 - f) ** 3,
                3 * f**3 - 6 * f * f + 4,
                -3 * f**3 + 3 * f * f + 3 * f + 1,
                f**3,
            )
        )
        / 6
    )
    return i + np.arange(-1, 3), weights


class Surface:
    def __init__(self, width=24, height=29):
        self.w, self.h = width, height
        self.size = width * (height - 2) + 2

    def index(self, x, y):
        x = x + (self.w // 2) * ((y < 0) | (y >= self.h))
        y = np.minimum(abs(y), 2 * (self.h - 1) - y)
        return np.where(
            y == 0,
            0,
            np.where(y == self.h - 1, self.size - 1, 1 + (y - 1) * self.w + x % self.w),
        )

    def basis(self, u, v):
        i, wi = cubic(u * self.w)
        j, wj = cubic(v * (self.h - 1))
        col = self.index(i[:, :, None], j[:, None, :]).ravel()
        w = (wi[:, :, None] * wj[:, None, :]).ravel()
        return sparse.csr_matrix(
            (w, col, np.arange(len(u) + 1) * 16), shape=(len(u), self.size)
        )

    def regularizer(self):
        x, y = [
            a.ravel() for a in np.meshgrid(np.arange(self.w), np.arange(1, self.h - 1))
        ]
        eye = sparse.eye(self.size, format="csr")
        mid = eye[self.index(x, y)]
        lat = eye[self.index(x, y + 1)] + eye[self.index(x, y - 1)] - 2 * mid
        lon = eye[self.index(x + 1, y)] + eye[self.index(x - 1, y)] - 2 * mid
        co = np.sin(y * np.pi / (self.h - 1))
        return sparse.vstack(
            [lat, sparse.diags(0.28 / (co**2 + 0.03)) @ lon, eye * 0.045], format="csr"
        )

    def sample(self, u, v, param):
        vec = direction(u, v)
        if len(param) == 4:
            return vec * prior(v)[:, None] * param[0] + param[1:]
        return vec * (self.basis(u, v) @ param)[:, None]


def tangent_indices(dirs, vertices):
    # The extreme projected vertex defines the current linearized constraint.
    sel = ConvexHull(vertices).vertices
    return np.concatenate(
        [sel[np.argmax(n @ vertices[sel].T, axis=1)] for n in np.array_split(dirs, 24)]
    )


def fit(work, config):
    cams, points, tip = scene(work)
    train = [v for k, v in cams.items() if k not in config["holdout"]]
    planes = [support(c, work, 108) for c in train]
    normals = np.vstack(planes)
    limits = np.concatenate([n @ c.C for c, n in zip(train, planes)])
    u, v = grid(112, 69)
    rays = direction(u, v)
    body = rays * prior(v)[:, None]
    idx = tangent_indices(normals, body)
    A = np.c_[(normals * body[idx]).sum(axis=1), normals]
    # Similarity placement only. The direct profile itself stays fixed.
    from scipy.optimize import least_squares

    base = least_squares(
        lambda q: A @ q - limits, [1, 0, 0, 0], loss="soft_l1", f_scale=0.02
    ).x
    print("placed direct profile", base)
    model = Surface()
    sample = model.basis(u, v)
    reg = model.regularizer()
    norms = np.linalg.norm(points, axis=1)
    keep = (
        (norms > 0.4)
        & (norms < 1.23)
        & ~((points[:, 2] > 0) & (np.linalg.norm(points[:, :2], axis=1) < 0.048))
    )
    obs = model.basis(*uv_of(points[keep]))
    target = norms[keep]
    # More views of the same patch should not dominate the objective.
    freq = obs @ (obs.T @ np.ones(len(target)))
    weight = np.sqrt(12 / np.clip(freq, 6, 60))
    # Soft pole constraints on the fruit flesh. The stem is built separately.
    pole = sparse.eye(model.size, format="csr")[[0, -1]]
    p_target = np.array([tip[2] - (0.16 if config["stem"] else 0), tip[2]])
    ctrl = prior(
        np.r_[0, np.repeat(np.arange(1, model.h - 1) / (model.h - 1), model.w), 1]
    )
    initial = ctrl.copy()
    log = []
    for i in range(10):
        verts = rays * (sample @ ctrl)[:, None]
        idx = tangent_indices(normals, verts)
        a = sample[idx].multiply((normals * rays[idx]).sum(axis=1)[:, None])

        def robust(err, s):
            return (1 + (err / s) ** 2) ** (-0.375)

        s = max(0.009, 0.045 * 0.68**i)
        ws = robust(a @ ctrl - limits, s) * 0.72
        wp = robust(obs @ ctrl - target, 1.5 * s) * weight
        # Penalize nonsmooth deviations from the prior, without forcing symmetry.
        mat = sparse.vstack(
            [a.multiply(ws[:, None]), obs.multiply(wp[:, None]), reg * 3.6, pole * 3.5],
            format="csr",
        )
        rhs = np.r_[limits * ws, target * wp, (reg @ initial) * 3.6, p_target * 3.5]
        update = sparse.linalg.spsolve((mat.T @ mat).tocsc(), mat.T @ rhs)
        ctrl = ctrl * 0.3 + update * 0.7
        log.append(
            {
                "iteration": i + 1,
                "median_linearized_support": float(np.median(abs(a @ ctrl - limits))),
                "median_point_radial_error": float(np.median(abs(obs @ ctrl - target))),
            }
        )
        print(log[-1])
    if not np.isfinite(ctrl).all() or ctrl.min() <= 0:
        raise ValueError("Invalid surface fit")
    np.savez(work / "fit.npz", direct=base, optimized=ctrl)
    (work / "trace.json").write_text(json.dumps(log, indent=2))
    return base, ctrl
