"""Small-strain, mesh-specific two-patch compression surrogate. SI internally."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def remesh(m):
    import igl
    import trimesh
    from skimage.measure import marching_cubes

    pitch = max(m.extents) / 42
    coords = [
        np.arange(-w / 2 - 1.43 * pitch, w / 2 + 1.75 * pitch, pitch) for w in m.extents
    ]
    grid = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1) + m.bounds.mean(0)
    sdf = igl.signed_distance(
        grid.reshape(-1, 3), m.vertices, m.faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
    )[0]
    v, f, *_ = marching_cubes(
        sdf.reshape(grid.shape[:-1]), level=0, allow_degenerate=False
    )
    t = trimesh.Trimesh(v * pitch + grid[0, 0, 0], f)
    t.fix_normals()
    t = trimesh.smoothing.filter_taubin(t, iterations=3)
    if len(t.faces) > 1200:
        t = t.simplify_quadric_decimation(face_count=1200)
    return t


def thin(mesh):
    return bool(mesh.volume / mesh.convex_hull.volume < 0.12)


def proxy(mesh, soft=True):
    if soft and thin(mesh):
        return mesh.copy(), 1.0
    if soft:
        try:
            small = remesh(mesh)
            if (
                small.is_volume
                and small.body_count == mesh.body_count
                and small.euler_number == mesh.euler_number
                and abs(small.volume / mesh.volume - 1) < 0.04
                and np.max(abs(small.extents / mesh.extents - 1)) < 0.05
            ):
                scale = (mesh.volume / small.volume) ** (1 / 3)
                small.apply_scale(scale)
                return small, float(scale)
        except (ImportError, RuntimeError, ValueError):
            pass
    n = len(mesh.faces)
    for size in sorted({min(n, k) for k in (640, 1280, 2560, 5120, n)}):
        small = (
            mesh.simplify_quadric_decimation(face_count=size)
            if size < n
            else mesh.copy()
        )
        if (
            not small.is_volume
            or small.euler_number != mesh.euler_number
            or small.body_count != mesh.body_count
        ):
            continue
        scale = (mesh.volume / small.volume) ** (1 / 3)
        if abs(scale**-3 - 1) < 0.04:
            small.apply_scale(scale)
            return small, float(scale)
    raise ValueError("无法保持封闭体积")


def stiffness(v, t, nu):
    """Linear tetrahedron K at E=1 Pa. Index order is vertex, then x/y/z."""
    x = v[t]
    D = x[:, 1:] - x[:, :1]
    volume = abs(np.linalg.det(D)) / 6
    if volume.min() <= 1e-20:
        raise ValueError("退化四面体")
    grad = np.linalg.inv(D).transpose(0, 2, 1)
    g = np.concatenate((-grad.sum(1, keepdims=True), grad), 1)
    mu = 1 / (2 * (1 + nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    blocks = lam * np.einsum("nia,njb->niajb", g, g) + mu * np.einsum(
        "nib,nja->niajb", g, g
    )
    blocks += mu * np.einsum("nik,njk,ab->niajb", g, g, np.eye(3))
    dofs = (t[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
    rows = np.repeat(dofs, 12, axis=1)
    cols = np.tile(dofs, (1, 12))
    k = coo_matrix(
        (
            (blocks.reshape(-1, 144) * volume[:, None]).ravel(),
            (rows.ravel(), cols.ravel()),
        ),
        shape=(3 * len(v),) * 2,
    )
    return k.tocsc(), float(volume.sum())


def compliance(mesh, nu):
    """A unit compressive force along each bounding axis at three contact scales.

    Distribute normal traction on the two opposed outer surface patches. Align
    the two resultants to remove torque; anchor only six rigid-body modes.
    """
    import tetgen

    if thin(mesh):
        raise ValueError("薄壁件不适用实体对捏模型")
    m, scale = proxy(mesh)
    if m.body_count != 1 or len(m.faces) > 5200:
        raise ValueError("静力求解需要单一闭合且可简化的网格")
    v, t, *_ = tetgen.TetGen(
        np.asarray(m.vertices), np.asarray(m.faces, np.int32)
    ).tetrahedralize(switches="pq1.3/7YQa" + format(m.volume / 500, ".14f"))
    v = np.asarray(v, float)
    if len(v) > 6000:
        raise ValueError("四面体规模超限")
    K, vol = stiffness(v, t, nu)
    if abs(vol / m.volume - 1) > 0.001:
        raise ValueError("四面体体积与网格不符")
    # Three non-collinear nodes, 3+2+1 constrained displacement components.
    a = int(v[:, 0].argmin())
    b = int(v[:, 0].argmax())
    h = np.cross(v[b] - v[a], v - v[a])
    c, j = np.unravel_index(abs(h).argmax(), h.shape)
    free = np.ones(K.shape[0], bool)
    free[[3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + j]] = False
    factor = splu(K[free, :][:, free])
    # Surface vertices and face area quadrature. TetGen can reorder vertices.
    from scipy.spatial import cKDTree

    dist, ix = cKDTree(v).query(m.vertices)
    if dist.max() > 1e-6:
        raise ValueError("表面节点未对齐")
    area = np.bincount(
        m.faces.ravel(), weights=np.repeat(m.area_faces / 3, 3), minlength=len(ix)
    )
    x = m.vertices - m.bounds.mean(0)
    rows = []
    for axis in range(3):
        transverse = np.delete(x, axis, axis=1)
        for radius in (0.004, 0.007, 0.010):
            centroids = []
            weights = []
            for sign in [-1, 1]:
                side = sign * x[:, axis]
                # Distance to the central ray and the visible support face.
                energy = (np.sum(transverse**2, axis=1) + (side.max() - side) ** 2) / (
                    2 * radius**2
                )
                energy[side <= 0] = np.inf
                w = np.exp(-(energy - np.min(energy))) * area
                w /= w.sum()
                weights.append(w)
                centroids.append(w @ x)
            delta = centroids[1] - centroids[0]
            length = np.linalg.norm(delta)
            force = np.zeros_like(v)
            force[ix] = (weights[0] - weights[1])[:, None] * (delta / length)
            rhs = force.ravel()[free]
            u = factor.solve(rhs)
            if np.linalg.norm(K[free, :][:, free] @ u - rhs) > 1e-4:
                raise ValueError("静力残差过大")
            response = float(rhs @ u)
            if not np.isfinite(response) or response <= 0:
                raise ValueError("柔度无效")
            rows.append(
                {
                    "axis": "XYZ"[axis],
                    "radius_mm": radius * 1000,
                    "span_mm": float(length * 1000),
                    "mm_per_N_at_100kPa": response * 0.01,
                }
            )
    return {"nu": nu, "tets": len(t), "proxy_scale": scale, "patches": rows}
