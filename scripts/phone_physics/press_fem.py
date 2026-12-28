"""Quasi-static inverse indentation template for a Z-up volume, mm, N and MPa.

The material energy and contact penalty both scale with Young's modulus.
Hence one forward curve per geometry and fixed nu serves all candidate E.
"""

import numpy as np
from numba import njit
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .elastic import proxy, stiffness


@njit(cache=True)
def rotation_in_place(F, R, cof):
    """Polar factor for positive det F. Scaled Newton iteration on 3x3 matrices."""
    for i in range(3):
        for j in range(3):
            R[i, j] = F[i, j]
    for _ in range(10):
        norm2 = inv2 = 0.0
        for i in range(3):
            for j in range(3):
                a, b, c, d = (i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3
                cof[i, j] = R[a, c] * R[b, d] - R[a, d] * R[b, c]
                norm2 += R[i, j] ** 2
                inv2 += cof[i, j] ** 2
        det = R[0, 0] * cof[0, 0] + R[0, 1] * cof[0, 1] + R[0, 2] * cof[0, 2]
        if not det > 0:
            return False
        gamma = np.sqrt(np.sqrt(inv2 / norm2) / det)
        delta = 0.0
        for i in range(3):
            for j in range(3):
                r = 0.5 * (gamma * R[i, j] + cof[i, j] / (gamma * det))
                delta += (r - R[i, j]) ** 2
                R[i, j] = r
        if delta < 1e-22:
            return True
    return False


@njit(cache=True)
def energy(
    x, t, inv, vol, mu, lam, tri, bary, weight, radius, center, penalty, corotated=False
):
    """Neo-Hookean or corotated solid, frictionless plane and spherical probe."""
    grad = np.zeros_like(x)
    F = np.empty((3, 3))
    C = np.empty((3, 3))
    R = np.empty((3, 3))
    value = 0.0
    min_j = 1.0
    for k in range(len(t)):
        a = t[k, 0]
        for i in range(3):
            for j in range(3):
                F[i, j] = 0.0
                for p in range(3):
                    F[i, j] += (x[t[k, p + 1], i] - x[a, i]) * inv[k, p, j]
        for i in range(3):
            for j in range(3):
                C[i, j] = (
                    F[(i + 1) % 3, (j + 1) % 3] * F[(i + 2) % 3, (j + 2) % 3]
                    - F[(i + 1) % 3, (j + 2) % 3] * F[(i + 2) % 3, (j + 1) % 3]
                )
        J = F[0, 0] * C[0, 0] + F[0, 1] * C[0, 1] + F[0, 2] * C[0, 2]
        if J <= 0.01:
            return np.inf, grad, 0.0, 0.0, J
        min_j = min(min_j, J)
        if corotated:
            # R.T @ F is symmetric. Exactly the minimized linear_corotated
            # energy in Genesis, for a current (not lagged) polar rotation.
            if not rotation_in_place(F, R, C):
                return np.inf, grad, 0.0, 0.0, J
            tr = -3.0
            diff = 0.0
            for i in range(3):
                for j in range(3):
                    tr += R[i, j] * F[i, j]
                    diff += (F[i, j] - R[i, j]) ** 2
            value += vol[k] * (mu * diff + 0.5 * lam * tr * tr)
        else:
            logj = np.log(J)
            value += vol[k] * (-mu * logj + 0.5 * lam * logj**2 - 1.5 * mu)
        for i in range(3):
            for j in range(3):
                if corotated:
                    stress = vol[k] * (
                        2 * mu * (F[i, j] - R[i, j]) + lam * tr * R[i, j]
                    )
                else:
                    value += 0.5 * mu * vol[k] * F[i, j] ** 2
                    stress = vol[k] * (mu * F[i, j] + (lam * logj - mu) * C[i, j] / J)
                for p in range(3):
                    h = stress * inv[k, p, j]
                    grad[t[k, p + 1], i] += h
                    grad[a, i] -= h
    top = 0.0
    bottom = 0.0
    for k in range(len(tri)):
        a, b, c = tri[k]
        for u in range(len(bary)):
            d, e, f = bary[u]
            z = d * x[a, 2] + e * x[b, 2] + f * x[c, 2]
            if z >= 0 and z < center[2] - radius:
                continue
            scale = weight[k, u] * penalty
            if z < 0:
                g = scale * z
                bottom -= g
                value += 0.5 * z * g
                grad[a, 2] += d * g
                grad[b, 2] += e * g
                grad[c, 2] += f * g
            else:
                h = d * x[a, 0] + e * x[b, 0] + f * x[c, 0] - center[0]
                w = d * x[a, 1] + e * x[b, 1] + f * x[c, 1] - center[1]
                r = np.sqrt(h * h + w * w + (z - center[2]) ** 2)
                if r < radius:
                    value += 0.5 * scale * (radius - r) ** 2
                    for i in range(3):
                        g = (
                            scale
                            * (r - radius)
                            / max(r, 1e-9)
                            * (d * x[a, i] + e * x[b, i] + f * x[c, i] - center[i])
                        )
                        grad[a, i] += d * g
                        grad[b, i] += e * g
                        grad[c, i] += f * g
                        if i == 2:
                            top += g
    return value, grad, top, bottom, min_j


def _equilibrium(u, objective, precondition):
    """Preconditioned L-BFGS with inversion rejection and reaction balance."""
    pairs = []
    E, g, top, base, j = objective(u)
    for step in range(600):
        if np.linalg.norm(g) < 2e-4 * max(1.0, top) and abs(top - base) < 0.001 * max(
            1.0, top
        ):
            return u, top, base, j, step
        q = g.copy()
        alpha = []
        for dx, dg, rho in reversed(pairs):
            a = rho * (dx @ q)
            q -= a * dg
            alpha.append(a)
        p = precondition(q)
        for (dx, dg, rho), a in zip(pairs, reversed(alpha)):
            p += dx * (a - rho * (dg @ p))
        size = 1.0
        for _ in range(36):
            v = u - size * p
            e, h, top, base, j = objective(v)
            if np.isfinite(e) and e <= E - 1e-4 * size * (g @ p):
                break
            size *= 0.5
        else:
            raise ValueError("压入求解线搜索失败")
        dx, dg = v - u, h - g
        if dx @ dg > 1e-14:
            pairs.append((dx, dg, 1.0 / (dx @ dg)))
            pairs = pairs[-14:]
        u, E, g = v, e, h
    raise ValueError(
        f"压入求解未收敛 {top:.3f} {base:.3f} 梯度 {np.linalg.norm(g):.4f}"
    )


def template(
    mesh,
    nu,
    radius_mm,
    offset_mm=(0.0, 0.0),
    penalty=3.0,
    depths=None,
    *,
    corotated=False,
    valid_prefix=False,
    prepared=False,
    mesh_out=None,
):
    """Constrain mean transverse translation and mean rotation, allow vertical motion."""
    import tetgen

    if not (0 <= nu < 0.5 and radius_mm > 0 and penalty > 0):
        raise ValueError("接触参数无效")
    m = mesh if prepared else proxy(mesh)[0]
    if not m.is_volume or m.body_count != 1 or len(m.faces) > 5200:
        raise ValueError("需要单个封闭可简化物体")
    v, t, *_ = tetgen.TetGen(
        np.asarray(m.vertices), np.asarray(m.faces, np.int32)
    ).tetrahedralize(switches="pq1.3/7YQa" + format(m.volume / 500, ".14f"))
    if len(v) > 6000:
        raise ValueError("有限元网格过大")
    if mesh_out is not None:
        mesh_out.update(vertices_m=v.copy(), tetrahedra=t.copy())
    v = np.array(v, dtype=float) * 1000
    t = np.asarray(t, np.int32)
    dist, ids = cKDTree(v).query(m.vertices * 1000)
    if max(dist) > 1e-4:
        raise ValueError("表面点未对齐")
    v -= np.r_[np.mean(v[ids, :2], 0), v[:, 2].min()]
    tri = ids[m.faces]
    bary = np.array(
        [
            [1 / 3] * 3,
            [0.6, 0.2, 0.2],
            [0.2, 0.6, 0.2],
            [0.2, 0.2, 0.6],
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.05, 0.05, 0.9],
        ]
    )
    weight = m.area_faces[:, None] * 1e6 / len(bary) * np.ones((1, len(bary)))
    samples = (bary @ v[tri]).reshape(-1, 3)
    r2 = ((samples[:, :2] - offset_mm) ** 2).sum(1)
    valid = r2 < radius_mm**2
    if not valid.any():
        raise ValueError("压头未覆盖物体")
    start = np.max(samples[valid, 2] + np.sqrt(radius_mm**2 - r2[valid]))
    inv = np.linalg.inv(v[t[:, 1:]] - v[t[:, :1]]).transpose(0, 2, 1).copy()
    vol = 1 / np.abs(np.linalg.det(inv)) / 6
    mu = 0.5 / (1 + nu)
    lam = 2 * mu * nu / (1 - 2 * nu)
    K, volume = stiffness(v, t, nu)
    if abs(volume / (m.volume * 1e9) - 1) > 0.001:
        raise ValueError("体积不匹配")
    a = v - v.mean(0)
    modes = [np.tile(e, (len(v), 1)) for e in np.eye(3)[:2]] + [
        np.cross(e, a) for e in np.eye(3)
    ]
    B = np.linalg.qr(np.stack([e.ravel() for e in modes], axis=1))[0]

    def project(g):
        return g - B @ (B.T @ g)

    u = np.zeros(v.size)
    rows = []
    if depths is None:
        depths = np.r_[0.25, 0.5, 1.0, np.arange(1.5, 16.1, 0.5)]
    stop = None
    for depth in depths:
        center = np.r_[offset_mm, start - depth]

        def objective(d, center=center):
            e, g, top, bottom, j = energy(
                v + d.reshape(-1, 3),
                t,
                inv,
                vol,
                mu,
                lam,
                tri,
                bary,
                weight,
                radius_mm,
                center,
                penalty,
                corotated,
            )
            return e, project(g.ravel()), top, bottom, j

        z = v + u.reshape(-1, 3)
        diag = np.full_like(z, 0.005)
        close = (np.linalg.norm(z[ids] - center, axis=1) < radius_mm + 2) | (
            z[ids, 2] < 1.0
        )
        diag[ids[close], 2] += 1.5
        M = splu(K + diags(diag.ravel()))

        def precondition(g, M=M):
            return project(M.solve(g))

        try:
            u, top, base, j, steps = _equilibrium(u, objective, precondition)
            if rows and top <= rows[-1][1]:
                raise ValueError("有限元反力非单调")
        except ValueError as err:
            if not valid_prefix or not rows:
                raise
            stop = {"depth_mm": float(depth), "reason": str(err)}
            break
        rows.append([float(depth), float(top), float(base), float(j), int(steps)])
    if np.any(np.diff(np.asarray(rows)[:, 1]) <= 0):
        raise ValueError("有限元反力非单调")
    return {
        **({"stop": stop} if valid_prefix else {}),
        **({"law": "linear_corotated"} if corotated else {}),
        "nu": nu,
        "radius_mm": float(radius_mm),
        "offset_mm": list(offset_mm),
        "penalty_per_mm": penalty,
        "vertices": len(v),
        "elements": len(t),
        "curve": rows,
    }
