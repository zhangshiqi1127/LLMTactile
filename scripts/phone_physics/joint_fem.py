"""Pressure-conditioned static response on the reconstructed solid, SI units."""

import numpy as np
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from .assets import digest
from .elastic import proxy, stiffness
from .records import ROOT


def surface_load(m, sigma):
    # Average nodal traction with a seven-point triangle quadrature. Important
    # when a reconstructed planar face is much larger than the tactile patch.
    b = np.array(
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
    tri = m.triangles - m.bounds.mean(0)
    x = (b @ tri).reshape(-1, 3)
    candidates = []
    for axis in range(3):
        weights = []
        r2 = np.sum(np.delete(x, axis, axis=1) ** 2, 1)
        for sign, r in zip((-1, 1), sigma):
            side = sign * x[:, axis]
            z = (r2 + (side.max() - side) ** 2) / (2 * r * r)
            z[side <= 0] = np.inf
            a = np.exp(z.min() - z).reshape(-1, len(b)) @ b * m.area_faces[:, None]
            w = np.bincount(m.faces.ravel(), a.ravel(), minlength=len(m.vertices))
            weights.append(w / w.sum())
        w = weights[0] - weights[1]
        dx = -w @ m.vertices
        l = np.linalg.norm(dx)
        candidates.append((float(l * 1000), axis, w[:, None] * (dx / l)))
    return candidates


def response(mesh, rows, grid):
    import tetgen

    m, _ = proxy(mesh)
    if m.body_count != 1 or len(m.faces) > 5200:
        raise ValueError("需要单一闭合实体")
    v, t, *_ = tetgen.TetGen(
        np.asarray(m.vertices), np.asarray(m.faces, np.int32)
    ).tetrahedralize(switches="pq1.3/7YQa" + format(m.volume / 500, ".14f"))
    v = np.asarray(v, float)
    if len(v) > 6000:
        raise ValueError("网格超限")
    dist, ix = cKDTree(v).query(m.vertices)
    if dist.max() > 1e-6:
        raise ValueError("表面节点未对齐")
    # Only six rigid modes constrained, same convention as elastic.compliance.
    a, b = v[:, 0].argmin(), v[:, 0].argmax()
    h = np.cross(v[b] - v[a], v - v[a])
    c, j = np.unravel_index(abs(h).argmax(), h.shape)
    free = np.ones(v.size, bool)
    free[[3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + j]] = False
    forces = []
    axes = []
    for r in rows:
        # Unknown 3D orientation. Keep the nearest alternative for sensitivity testing.
        opts = sorted(
            surface_load(m, np.clip(r["sigma_mm"], 1.5, 10) * 0.001),
            key=lambda q: abs(q[0] - r["gap"][0]),
        )
        r["response"] = []
        for span, axis, load in opts[:2]:
            f = np.zeros_like(v)
            f[ix] = load
            forces.append(f.ravel())
            axes.append(axis)
            r["response"].append(
                dict(axis="XYZ"[axis], span_mm=span, closure=[], transverse=[])
            )
    F = np.stack(forces, 1)
    area = m.area_faces
    area = np.bincount(m.faces.ravel(), np.repeat(area / 3, 3))
    area /= area.sum()
    x = m.vertices - area @ m.vertices
    proj = np.linalg.pinv(x.T @ (x * area[:, None])) @ (x.T * area)
    for nu in grid:
        K, vol = stiffness(v, t, nu)
        if abs(vol / m.volume - 1) > 0.001:
            raise ValueError("体积不一致")
        K = K[free, :][:, free]
        U = np.zeros_like(F)
        U[free] = splu(K).solve(F[free])
        if np.linalg.norm(K @ U[free] - F[free]) > 1e-4:
            raise ValueError("FEM 残差过大")
        for i, axis in enumerate(axes):
            # Average projected transverse strain over the two remaining axes.
            # Endpoint observations cannot identify rotation about the grasp axis.
            grad = proj @ U[:, i].reshape(-1, 3)[ix]
            axial = F[:, i] @ U[:, i] * 0.01
            if not np.isfinite(axial) or axial <= 0:
                raise ValueError("FEM 响应无效")
            q = rows[i // 2]["response"][i % 2]
            q["closure"].append(float(axial))  # mm / N at E = 100 kPa
            q["transverse"].append(
                float(np.delete(grad.diagonal(), axis).mean() * 1e-5)
            )


def templates(p, events):
    import trimesh

    rows = [r for r in events if r["kind"] == "squeeze"]
    if not rows:
        return []
    path = ROOT / p["geometry"]["file"]
    if digest(path) != p["geometry"]["sha256"]:
        raise ValueError("网格已变更")
    grid = sorted(
        {
            0.05,
            0.10,
            0.15,
            0.20,
            0.25,
            0.30,
            0.35,
            0.38,
            0.40,
            0.42,
            0.44,
            0.46,
            0.48,
            float(p["estimated"]["nu"]),
        }
    )
    response(trimesh.load(path, process=False), rows, grid)
    return grid
