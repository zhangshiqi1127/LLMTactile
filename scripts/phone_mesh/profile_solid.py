"""Guided hollow profiles and attached fins, spouts or handles in a shared frame."""

import numpy as np
import trimesh


def polygon(points):
    p = np.array(points, dtype=np.float32, copy=True)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 3
        or not np.isfinite(p).all()
        or np.any(p[:, 0] < 0)
        or np.ptp(p, axis=0).min() <= 0
    ):
        raise ValueError("轮廓需要至少三个 [非负半径, 高度] 点")
    return p


def distance(u, z, p):
    """Signed distance to a polygon in the meridian plane, negative inside."""
    inside = np.zeros(np.broadcast_shapes(u.shape, z.shape), bool)
    result = np.full_like(inside, np.inf, dtype=np.float32)
    for (x, y), (a, b) in zip(p, np.roll(p, -1, axis=0)):
        dx, dy = a - x, b - y
        if dx == 0 and dy == 0:
            continue
        t = np.clip(((u - x) * dx + (z - y) * dy) / (dx * dx + dy * dy), 0, 1)
        d2 = (u - x - dx * t) ** 2 + (z - y - dy * t) ** 2
        np.minimum(result, d2, out=result)
        if dy:
            inside ^= ((z > y) != (z > b)) & (u < x + dx * (z - y) / dy)
    return np.where(inside, -1, 1).astype("f") * np.sqrt(result)


def merge(field, part, blend):
    if blend:
        h = np.maximum(0, blend - abs(field - part))
        field[:] = np.minimum(field, part) - h * h / (4 * blend)
    else:
        np.minimum(field, part, out=field)


def build_profile(spec):
    """Sample a union, keeping wall and handle topology during simplification."""
    from skimage.measure import marching_cubes

    shells = spec.get("profiles", [])
    fins = spec.get("extrusions", [])
    if not shells:
        raise ValueError("profile 至少需要一条旋转轮廓")
    outlines = [polygon(part["points"]) for part in [*shells, *fins]]
    points = np.vstack(outlines)
    span = float(points[:, 0].max())
    for part in shells:
        if not 0 < part.get("aspect", 1) <= 1:
            raise ValueError("截面深宽比应在 (0,1] 内")
    for part in fins:
        width = part.get("half_width", 0)
        count = part.get("count", 1)
        if (
            not 0 < width <= span
            or not 0 <= part.get("round", 0) <= width
            or type(count) is not int
            or not 1 <= count <= 96
        ):
            raise ValueError("请检查挤出截面的半宽、倒角和重复数")
        span = max(span, float(np.hypot(max(x for x, _ in part["points"]), width)))
    low, high = points[:, 1].min(), points[:, 1].max()
    step = max(float(high - low), span * 2) / 272
    pad = 5 * step
    grid = np.arange(-span - pad, span + pad, step, dtype="f")
    z = np.arange(low - pad, high + pad, step, dtype="f")
    x, y = grid[:, None], grid[None, :]
    field = np.full((len(grid), len(grid), len(z)), np.inf, dtype="f")

    for part, p in zip([*shells, *fins], outlines):
        blend = part.get("blend", 0)
        if not 0 <= blend <= pad:
            raise ValueError("连接圆滑半径超过网格留边")
        extrude = "half_width" in part
        if extrude:
            angle = np.arctan2(y, x) - np.deg2rad(part.get("azimuth", 0))
            period = 2 * np.pi / part.get("count", 1)
            angle = (angle + period / 2) % period - period / 2
            radius = np.hypot(x, y)
            u = radius * np.cos(angle)
            edge = abs(radius * np.sin(angle)) - part["half_width"]
        else:
            u = np.hypot(x, y / part.get("aspect", 1))
            if p[0, 0] == p[-1, 0] == 0:
                # Extend solid end caps across the axis to avoid a pinhole.
                p[[0, -1], 0] = -pad

        # Interpolate a 2D distance table in bounded slabs instead of computing
        # all segment distances for each voxel.
        delta = step / 3
        lower = min(0, u.min()) - delta
        knots = np.arange(lower, min(u.max(), span + pad) + 3 * delta, delta, dtype="f")
        table = distance(knots[:, None], z[None, :], p)
        index = np.clip((u - lower) / delta, 0, len(knots) - 2)
        left = index.astype("i")
        frac = (index - left).astype("f")[:, :, None]
        for k in range(0, len(z), 24):
            sl = slice(k, k + 24)
            v = (1 - frac) * table[left, sl] + frac * table[left + 1, sl]
            if extrude:
                r = part.get("round", 0)
                a, b = v + r, edge[:, :, None] + r
                v = np.minimum(np.maximum(a, b), 0) + np.hypot(a.clip(0), b.clip(0)) - r
            merge(field[:, :, sl], v, blend)

    v, f, _, _ = marching_cubes(field, 0, allow_degenerate=False)
    body = trimesh.Trimesh(v, f, process=False)
    if body.volume < 0:
        body.invert()
    trimesh.smoothing.filter_taubin(body, iterations=5)
    from export import geometry_check

    # Smoothing can fold the narrow junctions of a double wall. Always start
    # again from the dense mesh, never repair by sealing the hollow structure.
    for target in (38000, 60000, 90000):
        coarse = (
            body.simplify_quadric_decimation(face_count=target)
            if len(body.faces) > target
            else body
        )
        smooth = trimesh.smoothing.filter_taubin(coarse.copy(), iterations=3)
        for candidate in (smooth, coarse):
            if candidate.euler_number != body.euler_number:
                continue
            try:
                geometry_check(candidate, allow_handles=True)
            except ValueError:
                continue
            return candidate
    raise ValueError("薄壁简化后几何校验失败，请检查轮廓间隙和连接位置。")
