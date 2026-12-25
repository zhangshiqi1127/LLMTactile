"""Thin closed surfaces for gathered cloth and compressed flexible packages."""

import numpy as np


def ribbon(pts, radii, settings):
    """An open, corrugated sleeve. Its two rims are offset, not filled discs."""
    x, y, z = pts
    a, b, c = radii
    wall = settings["wall"]
    phase = settings.get("phase", 0)
    waves = settings.get("waves", 4)
    ripple = settings.get("ripple", 0.12)
    if not 0 < wall < min(a, c) or not 0 <= ripple < 0.35 or not waves >= 1:
        raise ValueError("请检查折带壁厚、起伏或周期")
    v = y / b
    u = x / a + 0.16 * np.sin(2.7 * v + phase) + 0.12 * v * z / c
    w = z / c + 0.1 * np.sin(3.3 * v + phase + 1)
    t = np.arctan2(w, u)
    rho = np.hypot(u, w)
    f = t * waves + phase + v * 1.7
    val = 1 + ripple * (
        np.sin(f) + 0.59 * np.sin(3 * t - 3 * v + phase) + 0.32 * np.sin(2 * f + v * 3)
    )
    # Convert the implicit offset to a thickness approximately normal to the ellipse.
    gradient = np.hypot(np.cos(t) / a, np.sin(t) / c)
    shell = abs(rho - val) / gradient - wall * 0.5
    trim = abs(y + 0.16 * b * np.sin(t * 3 + phase)) - b * (
        0.83 + 0.23 * np.sin(t) + 0.09 * np.sin(t * 6 + phase)
    )
    return np.maximum(trim, shell)


def sleeve_bounds(radii, settings):
    return radii * np.array([2.4, 1.45, 2.1]) + settings["wall"]


def _finish(rings, centres):
    from templates import lathe

    points = np.vstack([np.vstack(rings), centres])
    model = lathe(np.asarray(rings), centres, np.ptp(points, axis=0))
    model.vertices += 0.5 * (points.min(0) + points.max(0))
    model.vertices = model.vertices[:, [2, 0, 1]]
    return model


def pleated_shell(spec):
    """Sweep a returning meridian through a shared angular warp.

    An axial return creates another physical wall. The same phase field
    deforms all walls at a given station to keep adjacent plies ordered.
    """
    steps = spec.get("samples", 160)
    k = spec["folds"]
    path = np.asarray(spec["path"], float)
    controls = np.asarray(spec["warp"], float)
    if (
        type(k) is not int
        or not 3 <= k <= 32
        or type(steps) is not int
        or not 10 * k <= steps <= 512
    ):
        raise ValueError("每道褶至少十个角向采样点")
    if (
        path.ndim != 2
        or path.shape[1] != 2
        or len(path) < 2
        or np.any(path[:, 1] <= 0)
        or not np.isfinite(path).all()
    ):
        raise ValueError("折层路径应给出轴位置和正半径")
    if (
        controls.ndim != 2
        or controls.shape[1] != 5
        or not np.all(np.diff(controls[:, 0]) > 0)
        or not np.isfinite(controls).all()
    ):
        raise ValueError("形变控制截面应按轴向递增")
    if (
        not 0 <= spec.get("core", 0) < path[:, 1].max()
        or not 0 <= spec.get("fullness", 0) <= 1
    ):
        raise ValueError("检查轴心半径及褶皱不均匀程度")
    t = np.arange(steps) * (2 * np.pi / steps)
    rings = []
    for x, r in path:
        amount, angle, offset, polygon = [
            np.interp(x, controls[:, 0], col) for col in controls.T[1:]
        ]
        a = t + np.deg2rad(angle)
        # Small asymmetries around the circumference of a folded panel.
        phase = k * t + 0.41 * np.sin(3 * t) + 0.27 * np.sin(5 * a)
        pleat = (
            0.72 * np.cos(phase)
            + 0.29 * np.sin(2 * phase)
            - 0.13 * np.cos(3 * phase)
            + 0.175 * np.sin(3 * t + x * 0.02)
        )
        edge = (
            0.55 * np.sin(4 * t)
            + 0.3 * np.sin(k * t + 1.42)
            + 0.23 * np.sin(2 * t + 0.8)
        )
        # Vary the spacing of the folds and protect the central shaft.
        core = spec.get("core", 0)
        if core:
            falloff = np.clip((r - core) / (core * 0.37), 0, 1)
            amount *= falloff
            offset *= falloff
        radius = r * (1 + amount * pleat)
        fullness = spec.get("fullness", 0)
        if fullness:
            radius = r * (
                1
                + amount
                * (
                    pleat * (0.79 + 0.39 * np.sin(3 * t + x * 0.021))
                    + 0.23 * np.sin(2 * t + 0.8)
                )
            )
            # Monotone angular shear in the *deformed* radius reduces the
            # regular star pattern of a concentric corrugation.
            edge += 0.46 * np.sin(3 * t + x * 0.042) + 0.27 * np.sin(9 * t + x * 0.07)
        if polygon > 0:
            # polygon is the local weight of a rounded octagonal handle.
            radius *= 1 + polygon * (
                np.cos(np.pi / 8) / np.cos(t % (np.pi / 4) - np.pi / 8) - 1
            )
        twist = (
            t
            + np.deg2rad(angle)
            + spec.get("curl", 0) * amount * r / np.max(path[:, 1])
        )
        if fullness:
            twist += (
                fullness
                * (1 - polygon)
                * (
                    0.195 * np.sin(2 * t + 0.6)
                    + 0.112 * np.cos(3 * t + 1.4)
                    + 0.32 * radius / np.max(path[:, 1])
                )
            )
        if "winding" in spec:
            # Angular shear by deformed radius keeps the different returns offset.
            # The shaft stays fixed. Use a smooth axial taper near the tie.
            start, end, radians = spec["winding"]
            if not start < end or abs(radians) > 2:
                raise ValueError("请检查卷绕区间和角度")
            u = np.clip((end - x) / (end - start), 0, 1)
            u = u * u * (3 - 2 * u)
            w = (radius - core).clip(0) / (np.max(path[:, 1]) - core)
            twist += radians * u * w
        rings.append(
            np.c_[radius * np.cos(twist), radius * np.sin(twist), x + offset * edge]
        )
    m = _finish(rings, [[0, 0, x] for x in path[[0, -1], 0]])
    if "drape" in spec:
        # Coherent warp in world space, shared by every layer and end cap.
        control = np.asarray(spec["drape"], float)
        if (
            control.ndim != 2
            or control.shape[1] != 6
            or len(control) < 2
            or min(control[:, 3:5].ravel()) <= 0
            or not np.isfinite(control).all()
            or not np.all(np.diff(control[:, 0]) > 0)
        ):
            raise ValueError("垂坠截面为轴位置、两轴偏移、两轴缩放、斜度")
        x, y, z = m.vertices.T.copy()
        dy, dz, sy, sz, slope = [
            np.interp(x, control[:, 0], col) for col in control.T[1:]
        ]
        m.vertices = np.c_[x + slope * z, dy + sy * y, dz + sz * z]
    return m


def compressed_seams(spec):
    """Cross-sections of a pillow pack, including compressed fins at both ends."""
    section = np.asarray(spec["sections"], float)
    if (
        section.ndim != 2
        or section.shape[1] != 6
        or len(section) < 3
        or not np.isfinite(section).all()
        or np.any(section[:, 1:3] <= 0)
        or np.any(np.diff(section[:, 0]) <= 0)
    ):
        raise ValueError("截面依次为轴位置、半宽、半高、偏心、褶皱权重、压封权重")
    seal_bend = spec.get("seal_bend", 1.0)
    if not 0 <= seal_bend <= 2:
        raise ValueError("封边弯曲系数应在零到二之间")
    n = spec.get("samples", 160)
    power = spec.get("power", 5)
    if type(n) is not int or not 32 <= n <= 512 or not 1.5 <= power <= 16:
        raise ValueError("检查周向采样数和截面指数")
    t = 2 * np.pi * np.arange(n) / n
    u, v = np.cos(t), np.sin(t)
    u, v = [np.sign(a) * np.where(abs(a) < 1e-10, 0, abs(a) ** 0.57) for a in (u, v)]
    radial = (abs(u) ** power + abs(v) ** power) ** (-1 / power)
    u, v = u * radial, v * radial
    if "crimp" in spec:
        # Resample by contour length. Power-law coordinates otherwise leave the
        # broad face with too few samples to resolve the press marks.
        pitch, amplitude = spec["crimp"]
        if not 0 < amplitude < section[:, 2].min() or not pitch > 0:
            raise ValueError("压纹深度需小于封口半厚度，节距需为正")
        dense = np.arange(8193) * (2 * np.pi / 8192)
        a, b = np.cos(dense), np.sin(dense)
        scale = (abs(a) ** power + abs(b) ** power) ** (-1 / power)
        arc = np.r_[0, np.hypot(np.diff(a * scale), np.diff(b * scale)).cumsum()]
        uv = np.arange(n) * arc[-1] / n
        u, v = [np.interp(uv, arc, q * scale) for q in (a, b)]
        # Keep the last cap strips distinct in float32, even when du/dv at
        # the corners approaches zero for a nearly rectangular section.
        u = 0.94 * u + 0.06 * np.cos(t)
    rings = []
    for x, w, h, center, f, seal in section:
        s = x / abs(section[[0, -1], 0]).max()
        ripple = (
            0.47 * np.sin(13 * u + 4 * s)
            + 0.36 * np.sin(7 * u - 6 * s)
            + 0.29 * np.sin(24 * u + 1.8 * s)
        )
        bend = spec["bend"] * (ripple + u**2 * (0.48 * np.cos(4 * s) - 0.61) + u * 0.24)
        y = w * u + f * 0.66 * np.sin(7 * u + 3 * s)
        z = (
            center
            + h * v
            + f * (bend + 0.75 * np.sin(12 * u + 9 * s) * np.cos(11 * u - 5 * s))
            + seal * seal_bend * bend
        )
        # Groove is a real recess on the back fold. It tapers out at the fins.
        hem = spec.get("hem")
        if hem:
            pos, width, height = hem
            z -= (
                height
                * np.exp(-(((y - pos) / width) ** 2))
                * np.maximum(0, -v) ** 4
                * h
                / section[:, 2].max()
            )
        # Rings stay transverse. End blades tilt at the tips as the seam wrinkles.
        xx = x + np.sign(x) * seal * spec.get("corner_extension", 0) * abs(u) ** 5
        if "crimp" in spec:
            # Paired dies emboss both faces, preserving the finite wall between them.
            wave = np.cos(2 * np.pi * y / pitch)
            z += seal * amplitude * v * (wave - 0.22 * np.cos(2 * np.pi * x / pitch))
            xx += np.sign(x) * seal * amplitude * wave
        rings.append(np.c_[y, z, xx])
    m = _finish(rings, [[0, row[3], row[0]] for row in section[[0, -1]]])
    if "crimp" in spec:
        if n % 2:
            raise ValueError("带压纹封边需要偶数个截面采样点")
        # A fan across a corrugated lip cuts through the thin foil. Pair each
        # front vertex with the one directly behind it and close the short strips.
        i = np.arange(n // 2)
        a, b = i, i + 1
        c, d = (-b) % n, (-a) % n
        cap = np.vstack([np.c_[a, b, c][:-1], np.c_[a, c, d][1:]])
        m.faces = np.vstack(
            [m.faces[: -2 * n], cap[:, ::-1], cap + (len(section) - 1) * n]
        )
        m.remove_unreferenced_vertices()
    return m


def rolled_strip(spec):
    """Wind a strip of finite thickness with its own edge and two free ends.

    Radius advances by one pitch per turn. A small, positive gap between
    consecutive turns preserves the winding when the ends are seen face-on.
    """
    import trimesh

    turns = spec["turns"]
    fraction = spec["fraction"]
    if not 1 <= turns <= 18 or not 0.15 <= fraction <= 0.97:
        raise ValueError("请检查卷绕圈数和层厚占比")
    n = int(np.ceil(turns * 88)) + 1
    t = np.linspace(0, turns, n)[:, None]
    a = 2 * np.pi * t
    # Snap exact quarter turns to the coordinate planes before triangulating the ends.
    cosine, sine = np.cos(a), np.sin(a)
    cosine[abs(cosine) < 1e-14] = 0
    sine[abs(sine) < 1e-14] = 0
    s = np.linspace(-1, 1, 17)[None, :]
    layers = []
    for side in (-1, 1):
        rho = (t + 0.62 + side * 0.5 * fraction) / (turns + 1)
        # A seam lifts the last partial turn. Warp is shared between
        # consecutive plies, so undulation never exchanges their order.
        rho = rho + 0.068 * np.maximum(t - turns + 0.26, 0) ** 2 / 0.26**2
        rho = rho * (1 + 0.021 * np.sin(3 * a + 2 * s) + 0.012 * np.sin(6 * a - 3 * s))
        x = s * (
            1
            - 0.012 * np.sin(2 * a + s)
            - 0.006 * np.sin(3 * a + t * 1.36)
            + 0.004 * side * s
        )
        layers.append(np.stack([x, rho * cosine, rho * sine], axis=2))
    vertices = np.asarray(layers).reshape(-1, 3)
    grid = np.arange(len(vertices)).reshape(2, n, -1)
    faces = []

    def connect(g):
        p, q, r, s = g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]
        for tri in [(p, q, r), (p, r, s)]:
            faces.append(np.stack(tri, axis=-1).reshape(-1, 3))

    for axis in range(3):
        for k in (0, -1):
            connect(np.take(grid, k, axis=axis))
    m = trimesh.Trimesh(vertices, np.vstack(faces), process=False)
    m.fix_normals()
    return m
