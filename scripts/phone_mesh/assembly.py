"""按实拍标注组合有孔、带柄、分材质物体的轮廓。所有坐标共用一个局部坐标系。"""

import numpy as np
import trimesh
from profile_solid import distance, merge
from scipy.spatial.transform import Rotation


def loft(spec):
    """Round or rectangular sections with independent centres, ribs and wall returns."""
    from templates import lathe

    n = spec.get("samples", 192)
    if type(n) is not int or not 16 <= n <= 1024:
        raise ValueError("截面采样数应在 16 到 1024 之间")
    rows = np.asarray(spec["rows"], float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 9
        or len(rows) < 2
        or not np.isfinite(rows).all()
        or spec.get("axis", "z") not in ("x", "z")
    ):
        raise ValueError("请提供至少两个有效截面和 X 或 Z 轴向")
    theta = np.arange(n) * 2 * np.pi / n
    rows = []
    for z, a, b, p, cx, cy, period, amp, phase in spec["rows"]:
        if min(a, b) <= 0 or p < 1 or abs(amp) >= 1 or int(period) != period:
            raise ValueError("请检查截面半径、指数和周期")
        # Equal angular intervals keep radial pleats aligned on inner and outer walls.
        x, y = np.cos(theta), np.sin(theta)
        radius = (abs(x) ** p + abs(y) ** p) ** (-1 / p)
        radius *= 1 + amp * np.cos(period * theta + np.deg2rad(phase))
        rows.append(np.c_[cx + x * a * radius, cy + y * b * radius, 0 * x + z])
    ends = [(r[4], r[5], r[0]) for r in (spec["rows"][0], spec["rows"][-1])]
    model = lathe(np.asarray(rows), ends, np.ones(3))
    if spec.get("axis") == "x":
        model.vertices = model.vertices[:, [2, 0, 1]]
    # Break exact coplanarity of long, skinny diagonal strips at recessed ends.
    model.vertices += np.random.default_rng(2025).uniform(
        -1e-6, 1e-6, model.vertices.shape
    )
    return model


def field_part(pts, part):
    """Ellipsoid, rounded block or polygonal extrusion in the part's local frame."""
    x, y, z = pts
    if "outline" in part:
        p = np.array(part["outline"], "f")
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
            raise ValueError("挤出截面至少需要三个点")
        if (
            not 0 <= part.get("round", 0) <= part["thickness"] / 2
            or part["thickness"] <= 0
        ):
            raise ValueError("挤出厚度或圆角无效")
        u = distance(x, y, p)
        v = abs(z) - part["thickness"] / 2
        r = part.get("round", 0)
        u, v = u + r, v + r
        return np.minimum(np.maximum(u, v), 0) + np.hypot(u.clip(0), v.clip(0)) - r
    radii = np.asarray(part["radii"], "f")
    if radii.shape != (3,) or radii.min() <= 0:
        raise ValueError("半轴应为三个正数")
    if "round" in part:
        r = part["round"]
        if not 0 <= r <= min(radii):
            raise ValueError("倒角不能大于最小半轴")
        dx, dy, dz = [abs(q) - a + r for q, a in zip(pts, radii)]
        outside = np.sqrt(dx.clip(0) ** 2 + dy.clip(0) ** 2 + dz.clip(0) ** 2)
        return outside + np.minimum(0, np.maximum(np.maximum(dx, dy), dz)) - r
    if "ring_radius" in part:
        return np.hypot(np.hypot(x, y) - part["ring_radius"], z) - part["tube_radius"]
    if "wave" in part:
        amplitude, period, phase = part["wave"]
        if period <= 0:
            raise ValueError("波纹周期应为正")
        z = z - amplitude * np.sin(x / period + phase) * np.cos(y / period)
    p = part.get("power", 2)
    if p < 1:
        raise ValueError("超椭球指数应至少为 1")
    return (sum(abs(q / a) ** p for q, a in zip(pts, radii)) ** (1 / p) - 1) * min(
        radii
    )


def build(spec):
    from export import geometry_check
    from skimage.measure import marching_cubes

    dims = np.asarray(spec["span"], float)
    steps = spec.get("samples", 260)
    if (
        dims.shape != (3,)
        or min(dims) <= 0
        or not np.isfinite(dims).all()
        or type(steps) is not int
        or not 64 <= steps <= 500
    ):
        raise ValueError("请检查组合体网格范围或采样数")
    step = max(dims) / steps
    axes = [
        np.arange(-n / 2 - 4 * step, n / 2 + 5 * step, step, dtype="f") for n in dims
    ]
    field = np.full([len(a) for a in axes], np.inf, "f")
    for part in spec["solids"]:
        center = np.array(part["center"], "f")
        rot = (
            Rotation.from_euler("xyz", part.get("rotation", [0, 0, 0]), degrees=True)
            .as_matrix()
            .astype("f")
        )
        if "outline" in part:
            rad = np.r_[np.abs(part["outline"]).max(0), part["thickness"] / 2]
        else:
            rad = np.array(part["radii"], float)
            if "wave" in part:
                rad[2] += abs(part["wave"][0])
        blend = part.get("blend", 0)
        if (
            center.shape != (3,)
            or rad.shape != (3,)
            or not np.isfinite([center, rad]).all()
            or min(rad) <= 0
            or blend < 0
        ):
            raise ValueError("请检查组合件中心、半轴和融合宽度")
        if "ring_radius" in part:
            r, b = part["ring_radius"], part["tube_radius"]
            if not r > b > 0:
                raise ValueError("环的主半径须大于管半径")
            rad = np.maximum(rad, [r + b, r + b, b])
        limits = abs(rot) @ rad + max(4 * step, blend * 2)
        # Sample only this part's support, in bounded slabs.
        boxes = [
            np.searchsorted(a, [c - r, c + r]) for a, c, r in zip(axes, center, limits)
        ]
        for i in range(*boxes[0], 16):
            sl = (
                slice(i, min(i + 16, boxes[0][1])),
                slice(*boxes[1]),
                slice(*boxes[2]),
            )
            if not field[sl].size:
                continue
            grid = np.ix_(*[a[s] - c for a, c, s in zip(axes, center, sl)])
            local = [
                sum(g * m for g, m in zip(grid, col) if abs(m) > 1e-6) for col in rot.T
            ]
            block = field_part(local, part)
            if part.get("cut"):
                np.maximum(field[sl], -block, out=field[sl])
            else:
                merge(field[sl], block, blend)
    if any((np.take(field, [0, -1], axis=i) <= 0).any() for i in range(3)):
        raise ValueError("组合件超出建模范围")
    if not (field < 0).any():
        raise ValueError("组合件中没有可重建的实体")
    v, f, *_ = marching_cubes(
        field.clip(-step * 3, step * 3), 0, allow_degenerate=False
    )
    m = trimesh.Trimesh(v, f, process=False)
    if m.volume < 0:
        m.invert()
    # Never silently discard a detached part or seal a hole.
    trimesh.smoothing.filter_taubin(m, iterations=6)
    for count in dict.fromkeys((28000, 52000, min(18000, len(f) * 3 // 4))):
        model = (
            m.simplify_quadric_decimation(face_count=count)
            if len(f) > count
            else m.copy()
        )
        if m.euler_number != model.euler_number:
            continue
        for passes in (0, 4):
            if passes:
                trimesh.smoothing.filter_taubin(model, iterations=passes)
            try:
                geometry_check(model, allow_handles=True)
            except ValueError:
                continue
            return model
    # Coplanar triangles from a flat tool handle can collapse to slivers under
    # unconstrained quadric minimisation. Keep one of the original endpoints.
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.array(m.vertices), face_matrix=np.array(m.faces)
        )
    )
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=31000,
        preservetopology=True,
        preservenormal=True,
        optimalplacement=False,
        qualitythr=0.65,
    )
    mesh = ms.current_mesh()
    result = trimesh.Trimesh(mesh.vertex_matrix(), mesh.face_matrix(), process=False)
    geometry_check(result, allow_handles=True)
    return result
