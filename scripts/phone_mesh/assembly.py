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
    if "bow" in part:
        # Translation of each slice, e.g. curved stalks, zero at both ends.
        offset = (1 - (z / radii[2]) ** 2).clip(0, 1)
        x, y = x - offset * part["bow"][0], y - offset * part["bow"][1]
        pts = x, y, z
    if "blade" in part:
        # Asymmetric pointed leaves with an arched midrib. The deformation
        # vanishes before the root, which remains joined to the stem.
        camber, ridge, taper = part["blade"]
        a, b, c = radii
        u, v = x / a, y / b
        if not 0 <= taper <= 0.8:
            raise ValueError("叶尖收缩量应在 0 到 0.8 之间")
        mid = camber * (1 - u * u) - ridge * v * v
        if "veins" in part:
            count, scale = part["veins"]
            mid += (
                scale * np.cos(count * np.pi * (u - 0.47 * abs(v))) * (1 - u**2).clip(0)
            )
        return (
            np.sqrt(
                u * u + (v / (1 - taper * u).clip(0.25)) ** 2 + ((z - mid) / c) ** 2
            )
            - 1
        ) * c
    if "sleeve" in part:
        from folds import ribbon

        return ribbon(pts, radii, part["sleeve"])
    if "profile" in part:
        from profile_solid import polygon

        return distance(np.hypot(x, y), z, polygon(part["profile"]))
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
    if "ribs" in part:
        period, height = part["ribs"]
        if not period > 0 or not 0 < height < radii[1] / 2:
            raise ValueError("起伏间隔或幅度无效")
        y = y / (
            1 + height / radii[1] * np.cos((x + 0.022 * z * z) * 2 * np.pi / period)
        )
        pts = x, y, z
    p = part.get("power", 2)
    if p < 1:
        raise ValueError("超椭球指数应至少为 1")
    return (sum(abs(q / a) ** p for q, a in zip(pts, radii)) ** (1 / p) - 1) * min(
        radii
    )


def sweep_cord(field, axes, step, cord):
    """Join a round cord to an assembly before surface extraction. Chord-length spline."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial import cKDTree

    p = np.asarray(cord.get("path"), float)
    r = cord.get("radius")
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or len(p) < 2
        or not np.isfinite(p).all()
        or not isinstance(r, (int, float))
        or not step * 1.5 <= r < max(field.shape) * step / 2
    ):
        raise ValueError("绳线需要至少两个三维控制点，半径至少为 1.5 个体素")
    if any(p[:, i].min() < a[0] or p[:, i].max() > a[-1] for i, a in enumerate(axes)):
        raise ValueError("绳线超出建模范围")
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if np.any(np.diff(t) <= 0):
        raise ValueError("绳线相邻控制点不能重合")
    curve = CubicSpline(t, p, bc_type="natural")
    path = curve(np.linspace(0, t[-1], int(np.ceil(3 * t[-1] / step)) + 1))
    tree = cKDTree(path)
    origin = np.array([a[0] for a in axes])
    grid = (path - origin) / step
    if np.any(grid.min(0) <= r / step + 1) or np.any(
        grid.max(0) >= np.array(field.shape) - 2 - r / step
    ):
        raise ValueError("绳线超出建模范围")
    # Rasterize only short sections of the sweep instead of a large dense volume.
    for group in np.array_split(path, 1 + len(path) // 48):
        lo, hi = (group.min(0) - origin - r) / step, (group.max(0) - origin + r) / step
        slices = tuple(slice(max(0, int(a) - 3), int(b) + 5) for a, b in zip(lo, hi))
        pts = np.stack(
            np.meshgrid(*[a[s] for a, s in zip(axes, slices)], indexing="ij"), -1
        )
        dist = tree.query(pts)[0] - r
        np.minimum(field[slices], dist, out=field[slices])
    return lambda v: tree.query(v)[0] - r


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
            if "blade" in part:
                rad[2] += sum(abs(v) for v in part["blade"][:2])
                rad[1] *= 1 + part["blade"][2]
            if "ribs" in part:
                rad[1] += abs(part["ribs"][1])
            if "bow" in part:
                rad[:2] += np.abs(part["bow"])
            if "veins" in part:
                rad[2] += abs(part["veins"][1])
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
        if "sleeve" in part:
            from folds import sleeve_bounds

            rad = sleeve_bounds(rad, part["sleeve"])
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
    tags = [sweep_cord(field, axes, step, c) for c in spec.get("cords", [])]

    def tag_material(mesh):
        if tags:
            v = mesh.vertices * step + [a[0] for a in axes]
            dist = np.minimum.reduce([fn(v) for fn in tags])
            weight = (1.4 - dist / step).clip(0, 1)
            if not weight.any():
                raise ValueError("细绳未保留在主体网格上")
            mesh.vertex_attributes["cord"] = weight
        return mesh

    if any((np.take(field, [0, -1], axis=i) <= 0).any() for i in range(3)):
        raise ValueError("组合件超出建模范围")
    if not (field < 0).any():
        raise ValueError("组合件中没有可重建的实体")
    if spec.get("exterior_only"):
        from scipy.ndimage import binary_fill_holes, gaussian_filter, grey_opening

        # Filter slits below one voxel before extracting the level set.
        if radius := spec.get("filter_voxels"):
            if type(radius) is not int or not 1 <= radius <= 3:
                raise ValueError("折片去噪半径应在一到三个体素之间")
            field = field.clip(-step * 3, step * 3)
            grid = np.indices((2 * radius + 1,) * 3) - radius
            ball = (grid**2).sum(0) <= radius**2
            field = grey_opening(field, footprint=ball)
            field = gaussian_filter(field, 0.9)

        # Sealed microscopic voids at sheet junctions are inaccessible. Keep
        # every void connected to the exterior, including through-openings.
        closed = binary_fill_holes(field <= 0) & (field > 0)
        field[closed] = -step
    v, f, *_ = marching_cubes(
        field.clip(-step * 3, step * 3), 0, allow_degenerate=False
    )
    m = trimesh.Trimesh(v, f, process=False)
    if spec.get("exterior_only") and m.body_count > 1:
        pieces = m.split(only_watertight=False, repair=False)
        # Zero-volume fragments have no centroid. Integrate signed volume
        # directly, without evaluating mass properties on such fragments.
        volumes = [
            abs(np.einsum("ij,ij->", piece.triangles[:, 0], piece.triangles_cross)) / 6
            for piece in pieces
        ]
        m = pieces[np.argmax(volumes)]
        if sum(volumes) - max(volumes) > max(volumes) * 0.0001:
            raise ValueError("存在分离的实体，请检查折片根部连接")
    if m.volume < 0:
        m.invert()
    if spec.get("exterior_only"):
        m = tag_material(simplify_walls(m, spec.get("triangles", 115000)))
        if "envelope" in spec:
            # Fit a rounded outline with a monotone radial map. Clipping
            # directly to the envelope would pinch the outer folds shut.
            start, width = spec["envelope"]
            if not 0 < start < 1 or not 0.1 <= width <= 1:
                raise ValueError("请检查包络起点和过渡长度")
            center = m.bounds.mean(0)
            radius = np.linalg.norm(2 * (m.vertices - center) / m.extents, axis=1)
            idx = radius > start
            r = radius[idx]
            scale = (start + width * np.tanh((r - start) / width)) / r
            m.vertices[idx] = center + (m.vertices[idx] - center) * scale[:, None]
            geometry_check(m, allow_handles=True)
        return m
    # The regular simplifier must preserve the resolved topology.
    trimesh.smoothing.filter_taubin(m, iterations=6)
    target = spec.get("triangles", 28000)
    if type(target) is not int or not 2000 <= target <= 180000:
        raise ValueError("请检查简化面数")
    for count in dict.fromkeys(
        (target, max(52000, target * 3 // 2), min(18000, len(f) * 3 // 4))
    ):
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
            return tag_material(model)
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
        targetfacenum=max(target, 31000),
        preservetopology=True,
        preservenormal=True,
        optimalplacement=False,
        qualitythr=0.65,
    )
    mesh = ms.current_mesh()
    result = trimesh.Trimesh(mesh.vertex_matrix(), mesh.face_matrix(), process=False)
    geometry_check(result, allow_handles=True)
    return tag_material(result)


def simplify_walls(m, target):
    """Preserve channels, avoid smoothing across the two sides of a fold."""
    import pymeshlab
    from export import geometry_check

    if type(target) is not int or not 2000 <= target <= 180000:
        raise ValueError("薄壁简化面数不合法")
    if len(m.faces) <= target:
        geometry_check(m, allow_handles=True)
        return m
    for optimize in (True, False):
        ms = pymeshlab.MeshSet()
        ms.add_mesh(
            pymeshlab.Mesh(
                vertex_matrix=np.array(m.vertices), face_matrix=np.array(m.faces)
            )
        )
        for budget in [min(len(m.faces), max(180000, target)), target]:
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=budget,
                preservetopology=True,
                preservenormal=True,
                optimalplacement=optimize,
                qualitythr=0.8,
            )
        mesh = ms.current_mesh()
        result = trimesh.Trimesh(
            mesh.vertex_matrix(), mesh.face_matrix(), process=False
        )
        try:
            geometry_check(result, expected_handles=1 - m.euler_number // 2)
        except ValueError:
            continue
        return result
    raise ValueError("折层简化后存在穿插，请提高面数或调整层间距")
