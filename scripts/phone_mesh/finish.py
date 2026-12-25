"""Object-space finishing of a photo texture, before UV padding or export."""

import cv2
import numpy as np
from surface_color import ease
from wrap_texture import remap


def validate(style, views):
    if "tint_rgb" in style and ("layers" in style or "transparent_profile" in style):
        raise ValueError("纯色替换不能叠加局部贴图或透明壁")
    if "layers" in style:
        from material_layers import validate_layers

        validate_layers(style["layers"], views)
    for group in ("swatches", "patches", "discs"):
        for spec in style.get(group, []):
            if spec["view"] not in views:
                raise ValueError("局部材质只能使用登记的训练视角")
    for spec in style.get("swatches", []):
        if (
            not 0 < spec["frequency"] < 1e5
            or not spec["zones"]
            or not all(1 <= z <= len(style.get("zones", [])) for z in spec["zones"])
        ):
            raise ValueError("请检查绒面贴图的采样频率和分区编号")
    if "soft_join" in style:
        code = style["soft_join"]
        groups = style.get("swatches", [])
        if (
            len(groups) != 2
            or sum(code in s["zones"] for s in groups) != 1
            or not style["zones"][code - 1].get("parts")
        ):
            raise ValueError("软接缝需要两种材质及唯一的部件分区")
    ink = np.asarray(style.get("ink_rgb", [255, 255, 255]), float)
    if ink.shape != (3,) or not ((0 <= ink) & (ink <= 255)).all():
        raise ValueError("印刷颜色需要三个 0 至 255 的 RGB 分量")
    for spec in style.get("patches", []):
        if "core_radius" in spec and (
            "polar" not in spec or not 0 < spec["core_radius"] <= spec["polar"][1]
        ):
            raise ValueError("中心保留半径应在极坐标投影范围内")
        a, b = spec["bounds"]
        if spec["axis"] not in ("x", "y", "z") or a == b or spec.get("scale", 1) <= 0:
            raise ValueError("局部投影的方向或比例错误")
        if "chroma" in spec:
            c, d = spec["chroma"]
            if c == d or not {c, d} <= {0, 1, 2} or spec.get("soften", 1) <= 0:
                raise ValueError("色差需要两个不同的 RGB 通道编号")
        if "rect" in spec and not spec.get("feather", 0) > 0:
            raise ValueError("局部矩形需要正的羽化宽度")
        if "polar" in spec:
            rate, limit = spec["polar"]
            if (
                min(rate, limit) <= 0
                or len(spec.get("center", [])) != 2
                or "chroma" not in spec
            ):
                raise ValueError("极坐标投影须指定中心、采样范围和色差通道")
    for spec in style.get("discs", []):
        low, high = spec["rim"]
        if not 0 <= low < high <= spec["end"] or spec.get("edge", 0.5) <= 0:
            raise ValueError("请检查卷边截面范围")
        if spec["sign"] not in (-1, 1) or spec["radius"] <= 0:
            raise ValueError("端面方向或半径错误")
    if not 0 <= style.get("metallic", 0) <= 1 or not 0 <= style.get("relief", 0) <= 2:
        raise ValueError("金属度应在 [0,1]，法线强度应在 [0,2]")


def region(im, rect):
    x, y, w, h = rect
    if x < 0 or y < 0 or min(w, h) < 4 or x + w > im.shape[1] or y + h > im.shape[0]:
        raise ValueError("照片取样超出范围")
    return im[y : y + h, x : x + w]


def grain(sample, xyz, normal, freq):
    """Mirror one clean high-pass sample on three planes, across UV seams."""
    mono = sample.mean(axis=2)
    residual = mono - cv2.GaussianBlur(mono, (0, 0), min(sample.shape[:2]) * 0.075)
    residual /= max(2.0, residual.std())
    weights = normal**4
    weights /= np.linalg.norm(weights, axis=1, keepdims=True).clip(1e-6)
    detail = np.zeros(len(xyz), "f")
    size = np.array(sample.shape[1::-1], "f") - 1
    for axis in range(3):
        plane = xyz[:, [(axis + 1) % 3, (axis + 2) % 3]] * freq + size * (axis + 0.27)
        coord = size - abs(plane % (2 * size) - size)
        detail += weights[:, axis] * remap(residual, coord)
    return detail.clip(-3, 3)


def fabric(work, specs, ids, p, n, rgb):
    from surface_color import diffuse

    for spec in specs:
        mask = np.isin(ids, spec["zones"])
        if not mask.any():
            raise ValueError("指定材质分区没有表面像素")
        sample = region(read(work, spec), spec["rect"])
        xyz = p[mask]
        values = rgb[mask]
        # Keep only broad, bounded tonal variation. Hard shadow edges in different
        # views should not be fused as permanent markings on a uniform fabric.
        ref = sample.mean((0, 1)) * spec.get("gain", 1.0)
        level = values.mean(1) - ref.mean()
        level *= 1 - ease((abs(level) - 18) / 30)
        subset = slice(None, None, max(1, len(values) // 180000))
        bias = diffuse(
            xyz[subset], level[subset, None], np.ones(len(xyz[subset])), xyz, 0.045, 0
        )
        detail = grain(sample, xyz, n[mask], spec["frequency"])
        rgb[mask] = ref + detail[:, None] * spec.get("contrast", 6) + bias * 0.17


def seam(data, valid, ids, rgb, style):
    """Smooth only the dye transition at a junction of two fabrics."""
    from layer_color import attribute_grid
    from trimesh.smoothing import laplacian_calculation

    swatches = style["swatches"]
    code = style["soft_join"]
    if not 1 <= code <= len(style["zones"]) or len(swatches) != 2:
        raise ValueError("软接缝需要两种材质和接缝部件所属的分区编号")
    parts = style["zones"][code - 1].get("parts")
    if not parts:
        raise ValueError("软接缝须绑定部件分区")
    mask = ids == code
    m = data[0]
    mix = np.isin(m.vertex_attributes["part_id"], parts).astype(float)
    kernel = laplacian_calculation(m)
    mix = attribute_grid(data, valid, kernel @ (kernel @ mix))
    delta = ease((mix - 0.31) / 0.38) - mask.astype("f")
    base = next(s for s in swatches if code not in s["zones"])
    dye = rgb[mask].mean(0) - rgb[np.isin(ids, base["zones"])].mean(0)
    rgb += delta[:, None] * dye


def read(work, spec):
    im = cv2.imread(str(work / "rgb" / (spec["view"] + ".png")))
    if im is None:
        raise ValueError("缺少局部材质照片")
    return im[:, :, ::-1].astype("f")


def accent(rgb, weights, p, extent, spec):
    # Reserve a distinctive colour for a single near-normal view. Reject
    # oblique duplicate images of it before blending or gap filling.
    axis = "xyz".index(spec["axis"])
    a, b = spec["bounds"]
    inside = (p[:, axis] * 2 / extent[axis] - a) / (b - a)
    c, d = spec["chroma"]
    delta = rgb[:, c] - rgb[:, d]
    weights *= 1 - ease((inside + 2) / 0.6) * ease((delta + 46) / 26)


def patches(work, cams, specs, p, n, extent, rgb):
    for spec in specs:
        cam = cams[spec["view"]]
        im = read(work, spec)
        axis = "xyz".index(spec["axis"])
        a, b = spec["bounds"]
        t = (p[:, axis] * 2 / extent[axis] - a) / (b - a)
        use = (t > (-1 if "chroma" in spec else 0)) & (n[:, axis] * np.sign(b - a) > 0)
        if not use.any():
            raise ValueError("局部投影为空")
        points = cam.project(p[use]) - 0.5
        center = np.asarray(spec.get("center", [0, 0]))
        points = (points - center) * spec.get("scale", 1) + center
        if "polar" in spec:
            # Use angular distance to the pole rather than stretching the
            # outermost camera pixels down the sides at grazing incidence.
            direction = (
                points
                - cam.project(
                    (np.eye(3)[axis] * np.sign(b - a) * extent[axis] * 0.5)[None]
                )[0]
                + 0.5
            )
            direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-5)
            norm = p[use] / extent
            angle = np.arccos(
                (norm[:, axis] * np.sign(b - a) / np.linalg.norm(norm, axis=1)).clip(
                    -1, 1
                )
            )
            points = center + direction * angle[:, None] * spec["polar"][0]
        col = remap(im, points)
        weight = ease(t[use])
        if "chroma" in spec:
            c, d = spec["chroma"]
            mat = ease((im[:, :, c] - im[:, :, d] - 1) / 7)
            mat = cv2.morphologyEx(mat, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
            outlines, _ = cv2.findContours(
                (mat > 0.5).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not outlines:
                raise ValueError("照片中未找到指定色差的图案")
            mat.fill(0)
            cv2.drawContours(mat, [max(outlines, key=cv2.contourArea)], -1, 1, -1)
            mat = cv2.GaussianBlur(mat, (0, 0), 1.65)
            leaf = remap(mat, points).clip(0, 1) * ease(1 + t[use])
            weight = np.maximum(leaf, weight * ease((col.max(1) - 35) / 68))
            if "polar" in spec:
                weight *= ease((spec["polar"][1] - angle * spec["polar"][0]) / 29)
            if "soften" in spec:
                # At the edge of the cap multiple oblique photos see
                # different silhouettes. Blend their low-frequency colour.
                from surface_color import diffuse

                zone = p[use]
                base = rgb[use]
                idx = slice(None, None, max(len(zone) // 140000, 1))
                smooth = diffuse(
                    zone[idx],
                    base[idx],
                    np.ones(len(zone[idx])),
                    zone,
                    spec["soften"],
                    base,
                )
                rgb[use] += (smooth - base) * ease(t[use] + 0.84)[:, None] * 0.72
        if "core_radius" in spec:
            radial = np.linalg.norm(points - center, axis=1)
            weight = np.maximum(weight, ease((spec["core_radius"] - radial) / 12))
        if "rect" in spec:
            x, y, w, h = spec["rect"]
            roi = region(im, spec["rect"])
            dist = np.minimum(points - [x, y], [x + w, y + h] - points).min(1)
            weight *= ease(dist / spec["feather"])
            if "match" in spec:
                # Match background dye, leaving dark embroidery intact.
                gain = rgb[use] - np.median(roi, axis=(0, 1))
                col += gain * ease((col.mean(1) - 80) / 90)[:, None] * spec["match"]
        mask = cv2.imread(str(work / "masks" / (spec["view"] + ".png")), 0)
        margin = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        weight *= ease((remap(margin, points) - 1) / 6)
        rgb[use] += (col - rgb[use]) * weight[:, None]


def discs(work, style, data, valid, profile, angle, radius, rgb):
    from layer_color import ring_coordinates

    ring = ring_coordinates(data, valid, len(profile))
    for spec in style["discs"]:
        sign = spec["sign"]
        order = ring if sign < 0 else len(profile) - 1 - ring
        end = spec["end"]
        take = order < end
        if not take.any():
            raise ValueError("端面截面范围无效")
        theta = np.deg2rad(angle[take] + spec.get("rotation", 0))
        uv = (
            np.column_stack((np.sin(theta), np.cos(theta) * sign))
            * radius[take, None]
            / spec["radius"]
        )
        xy = np.asarray(spec["center"]) + uv * spec["axes"]
        col = remap(read(work, spec), xy)
        # Avoid projecting the room, other side panels or fingers onto a rolled rim.
        rim = spec["rim"]
        roll = ease((order[take] - rim[0]) / (rim[1] - rim[0]))
        line = np.asarray(spec["metal"], float)
        tint = np.stack([np.interp(order[take], line[:, 0], v) for v in line.T[1:]], 1)
        col += roll[:, None] * (tint - col)
        rgb[take] += (col - rgb[take]) * ease(
            (end - order[take]) / spec.get("edge", 0.5)
        )[:, None]


def relief_map(texture, strength, patches):
    """Approximate tangent-space relief from native albedo detail. No mesh edits."""
    thumb = cv2.resize(
        texture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA
    ).astype("f")
    gray = thumb.mean(axis=2)
    signal = (gray - cv2.GaussianBlur(gray, (0, 0), 4)).clip(-36, 36) / 28
    for spec in patches:
        if "chroma" in spec:
            c, d = spec["chroma"]
            mask = ease((thumb[:, :, c] - thumb[:, :, d] + 14) / 20)
            signal += 1.75 * cv2.GaussianBlur(mask, (0, 0), 1.8)
    blur = cv2.GaussianBlur(signal, (0, 0), 0.76)
    dy, dx = np.gradient(blur)
    vectors = np.stack([-strength * dx, -strength * dy, np.ones_like(dx)], axis=-1)
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    return np.rint(127.5 * (1 + vectors)).astype("uint8")


def ambient(p, n):
    """Estimate short-range occlusion from surface samples in front of each normal."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    step = 0.013
    start = p.min(0) - 0.16
    grid = (p - start) / step
    bits = np.zeros(np.ceil(grid.max(axis=0) + 15).astype(int), "f")
    bits[tuple(np.rint(grid).astype(int).T)] = 1.0
    density = gaussian_filter(bits, 3.9)
    near = map_coordinates(density, (grid + n * 6.7).T, order=1)
    return ease((near - 0.037) / 0.126)


def balance_ink(col, reference):
    """Compress exposure differences only in the dominant saturated ink."""
    target = np.asarray(reference, dtype="f")
    hi, lo = target.argmax(), target.argmin()
    spread = col[:, hi] - col[:, lo]
    keep = ease((spread - 61) / 67)
    uv = (col - col.min(1)[:, None]) / np.ptp(col, axis=1)[:, None].clip(1)
    target_uv = (target - target.min()) / np.ptp(target).clip(1)
    keep *= ease((0.25 - abs(uv - target_uv).max(axis=1)) / 0.18)
    return col + (target - col) * keep[:, None] * 0.56
