"""Confidence-weighted texture reconstruction in object space, independent of UV seams."""

import cv2
import numpy as np
from mesh import project_mesh
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates


def ease(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def diffuse(xyz, rgb, strength, query, spacing, default):
    """Normalized convolution over an isotropic grid of surface observations."""
    lower = xyz.min(0) - 2 * spacing
    shape = np.ceil((xyz.max(0) - lower) / spacing).astype(int) + 3
    coord = (xyz - lower) / spacing
    idx = np.ravel_multi_index(np.rint(coord).astype(int).T, shape)
    coords = ((query - lower) / spacing).T.copy()

    def field(v):
        a = np.bincount(idx, v, minlength=np.prod(shape)).reshape(shape).astype("f")
        return map_coordinates(
            gaussian_filter(a, 1.27, mode="constant"), coords, order=1, mode="constant"
        )

    norm = field(strength)
    w = norm.clip(1.0e-10)
    est = np.stack([field(strength * channel) / w for channel in rgb.T], 1)
    # Distant extrapolation smoothly gives way to the next coarser support.
    scale = np.percentile(norm, 82)
    trust = ease(norm / max(1e-9, scale * 0.13))
    return est * trust[:, None] + default * (1 - trust[:, None])


def surface_mix(p, base, detail, weight, matte):
    """Separate confidence in fine markings from support for broad colour."""
    trust = ease((weight - 0.0003) / (0.16 if matte else 0.055))
    weak = trust < 0.9999
    out = detail.copy()
    if weak.any():
        good = np.flatnonzero(weight > 0.004)
        if not len(good):
            raise ValueError("没有可靠的表面观测")
        good = good[:: max(1, len(good) // 240000)]
        xyz = p[good]
        colors = base[good]
        strength = np.minimum(weight[good], 0.4) ** 0.65
        reference = np.median(colors, axis=0)
        estimate = reference
        for step in (0.23, 0.105, 0.049, 0.022, 0.010):
            estimate = diffuse(xyz, colors, strength, p[weak], step, estimate)
        out[weak] = estimate + (detail[weak] - estimate) * trust[weak, None]
    return out


def exposure(rgb, mask, target):
    value = rgb.max(2)
    level = np.percentile(value[mask > 0], 65)
    rgb = rgb * np.clip(target / max(15, level), 0.74, 2.15)
    low = cv2.resize(rgb.max(2), (180, 180), interpolation=cv2.INTER_AREA)
    fg = cv2.resize((mask > 0).astype("f"), (180, 180), interpolation=cv2.INTER_AREA)
    mean = cv2.GaussianBlur(low * fg, (0, 0), 6) / cv2.GaussianBlur(fg, (0, 0), 6).clip(
        0.005
    )
    rgb *= cv2.resize((target / mean.clip(15)).clip(0.93, 1.43), mask.shape[::-1])[
        :, :, None
    ]
    return rgb


def sample_camera(
    work, cam, data, p, n, matte, target, mirrored=None, trim=1.0, with_local=False
):
    k = cam.name
    rgb = cv2.imread(str(work / f"rgb/{k}.png"))[:, :, ::-1].astype("f")
    mask = cv2.imread(str(work / f"masks/{k}.png"), 0)
    depth, _ = project_mesh(data, cam, *mask.shape)
    if matte:
        rgb = exposure(rgb, mask, target)
    elif k.startswith("v"):
        rgb *= np.clip(
            target / max(10, np.percentile(rgb[mask > 0].max(1), 88)), 0.85, 1.28
        )
    margin = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    safety = max(4.0, np.sqrt(np.count_nonzero(mask)) * 0.024) * trim
    sample_p = p if mirrored is None else p * mirrored
    sample_n = n if mirrored is None else n * mirrored
    bias = cam.C.astype("f")
    pos = sample_p - bias
    q = pos @ cam.R.astype("f").T
    z = q[:, 2]
    px = q[:, :2] * (cam.K[0, 0].astype("f") / z[:, None]) + (
        cam.K[:2, 2] - 0.5
    ).astype("f")
    cos = (-sample_n * pos).sum(1) / np.linalg.norm(pos, axis=1)
    count = len(px)
    grid = np.pad(px, ((0, (-count) % 1024), (0, 0))).reshape(-1, 1024, 2)

    def sample(img):
        # cv.remap limits both dimensions to 32766 pixels.
        return cv2.remap(img, grid, None, cv2.INTER_LINEAR).reshape(-1, *img.shape[2:])[
            :count
        ]

    visible = ease((0.018 - abs(sample(depth) - z)) / 0.012)
    if mirrored is not None:
        visible = ease((0.12 - abs(sample(depth) - z)) / 0.09)
    clearance = ease((sample(margin) - safety * 0.46) / (safety * 1.35))
    wgt = visible * clearance * ease((cos - 0.14) / 0.43) * cos.clip(0, 1) ** 3.1
    colors = sample(rgb)
    if matte:
        # Shadowed boundary contamination should not be extrapolated.
        wgt *= ease((colors.max(1) / target - 0.44) / 0.30) ** 2
    if with_local:
        blurred = cv2.GaussianBlur(rgb, (0, 0), max(1.5, safety * 0.28))
        return colors, wgt, sample(blurred)
    return colors, wgt


def plain_lining(rgb, p, n, extents, axis, weight):
    """Suppress reflected prints on a uniformly glazed inner wall.

    The axis is given relative to the bounding box half-widths. The colour
    reference uses only directly observed inward-facing surface points.
    """
    center = np.asarray(axis, "f")
    if center.shape != (2,) or not np.isfinite(center).all() or np.any(abs(center) > 1):
        raise ValueError("内壁轴线应为归一化平面坐标")
    delta = p[:, :2] - center * np.asarray(extents[:2], "f") / 2
    radius = np.linalg.norm(delta, axis=1)
    inward = -(n[:, :2] * delta).sum(1) / radius.clip(1e-6)
    # Ignore the handle outside the cylindrical body and the lower end face.
    side = radius < min(extents[:2]) * 0.5
    observed = side & (inward > 0.8) & (weight > 0.015)
    if not observed.any():
        raise ValueError("内壁缺少直接观测，请补充杯口照片或去掉内壁提示")
    # Keep the observed light falloff towards the floor of a deep vessel.
    # Use a global fallback when few bands are directly visible.
    ref = np.median(rgb[observed], axis=0)
    z = p[:, 2] / extents[2]
    bands = []
    for level in np.linspace(-0.45, 0.45, 10):
        samples = observed & (abs(z - level) < 0.09)
        if samples.sum() >= 64:
            bands.append([level, *np.median(rgb[samples], axis=0)])
    if len(bands) > 1:
        levels, *channels = np.array(bands).T
        ref = np.stack([np.interp(z, levels, ch) for ch in channels], axis=1)
    blend = ease((np.maximum(inward, n[:, 2]) - 0.05) / 0.65) * side
    rgb += (ref - rgb) * (blend * 0.91)[:, None]


def continuous(work, cams, cfg, data, width):
    from mesh import chart_grid

    height = width // 2
    settings = cfg.get("appearance", {})
    matte = cfg.get("uniform_light", False)
    pos, norm, valid = chart_grid(data, height, width)
    p = pos[valid]
    n = norm[valid]
    del pos, norm
    views = cfg["texture_views"]
    if set(views) & set(cfg["holdout"]):
        raise ValueError("留出帧不能用于贴图")
    end_faces = settings.get("end_faces", {})
    if (
        not set(end_faces) <= set(views)
        or set(end_faces.values()) - {-1, 1}
        or (end_faces and cfg.get("mirror"))
    ):
        raise ValueError("端面照片需要指定训练视角和 ±1 方向，并关闭镜像")
    levels = []
    for k in views:
        if k.startswith("p"):
            im = cv2.imread(str(work / f"rgb/{k}.png"))[::5, ::5]
            mask = cv2.imread(str(work / f"masks/{k}.png"), 0)[::5, ::5]
            levels.append(np.median(im[mask > 0].max(1)) * (0.975 if matte else 1.05))
    target = np.float32(np.clip(np.median(levels) if levels else 200, 110, 235))
    layered = "shell" in settings or "sheet" in settings
    if settings.get("zones"):
        from layer_color import fill_zones, zones

        ids, (low, high) = zones(data, valid, p, cfg)
    if layered:
        from layer_color import color_centers, complete, condition, layers

        keys = set(settings.get("shell", settings.get("sheet", [])))
        if not keys <= set(views):
            raise ValueError("材质分区必须来自训练视角")
        if "shell" in settings:
            if (
                cfg.get("outline_family") != "vessel"
                or keys != set(views)
                or "sheet" in settings
            ):
                raise ValueError("薄壁材质分区与网格或视角不匹配")
        elif cfg.get("outline_family") != "sheet" or len(keys) != 2:
            raise ValueError("薄片材质需要正反两个视角")
        parts = layers(data, valid, settings)
        centers = color_centers(work, settings)
    total = np.zeros_like(p)
    detail = total.copy()
    mass = np.zeros(len(p), "f")
    mass_d = mass.copy()

    def add(rgb, w):
        high = w ** (2.0 if matte else 3.65)
        total[:] += rgb * w[:, None]
        detail[:] += rgb * high[:, None]
        mass[:] += w
        mass_d[:] += high

    for k in views:
        colors, s, *extra = sample_camera(
            work,
            cams[k],
            data,
            p,
            n,
            matte,
            target,
            with_local="sheet" in settings,
            trim=settings.get("trim", {}).get(k, 1),
        )
        if layered:
            condition(k, colors, s, parts, settings, centers, *extra)
        if settings.get("zones"):
            brightness = colors.mean(1)
            s *= ease(1 + (brightness - low) / 12) * ease(1 + (high - brightness) / 12)
        for spec in settings.get("patches", []):
            if "chroma" in spec:
                from finish import accent

                accent(colors, s, p, data[0].extents, spec)
        if k in end_faces:
            # Avoid projecting a bottom label onto the side or the handle.
            sign = end_faces[k]
            height_fraction = sign * p[:, 2] * (2 / data[0].extents[2])
            s *= ease((sign * n[:, 2] - 0.45) / 0.38) * ease(
                (height_fraction - 0.76) / 0.12
            )
        if k in settings.get("min_chroma", {}):
            # Reject gray background reflections on explicitly single-colour materials.
            saturation = np.ptp(colors, axis=1) / colors.max(1).clip(1)
            s *= ease((saturation - settings["min_chroma"][k]) / 0.14)
        add(
            colors,
            s * cfg["texture_weights"][k] * settings.get("weights", {}).get(k, 1.0),
        )
    missing = mass < 1e-5
    if "tint_rgb" in settings:
        # Keep the coverage diagnostic, never bake the room seen through a clear wall.
        atlas = np.empty((*valid.shape, 3), "uint8")
        atlas[:] = settings["tint_rgb"]
        return atlas, float(missing.mean())
    if missing.all():
        raise ValueError("没有可用于贴图的训练观测")
    if cfg.get("mirror"):
        sign = np.ones(3, "f")
        sign[cfg["mirror"]] = -1
        lack = ease(1 - mass / 0.21)
        idx = np.flatnonzero(lack > 0)
        if len(idx):
            for k in settings.get(
                "symmetry_sources", [key for key in views if key.startswith("p")]
            ):
                if k not in views:
                    raise ValueError("补色必须来自训练视角")
                rgb, w = sample_camera(
                    work, cams[k], data, p[idx], n[idx], matte, target, sign
                )
                w *= 0.39 * lack[idx]
                total[idx] += rgb * w[:, None]
                high = w ** (2.0 if matte else 3.65)
                detail[idx] += rgb * high[:, None]
                mass[idx] += w
                mass_d[idx] += high
    total /= mass[:, None].clip(1e-18)
    detail /= mass_d[:, None].clip(1e-24)
    detail = 0.76 * detail + 0.24 * total if matte else 0.95 * detail + 0.05 * total
    if layered:
        result = complete(p, total, detail, mass, parts, settings, centers)
    elif settings.get("zones"):
        result = fill_zones(p, total, detail, mass, ids, matte)
    else:
        result = surface_mix(p, total, detail, mass, matte)
    if "plain_inner_axis" in settings:
        plain_lining(result, p, n, data[0].extents, settings["plain_inner_axis"], mass)
    if settings.get("faces"):
        from wrap_texture import apply_faces

        apply_faces(work, settings, data, p, n, result)
    if settings.get("swatches"):
        from finish import fabric, seam

        fabric(work, settings["swatches"], ids, p, n, result)
        if settings.get("soft_join"):
            seam(data, valid, ids, result, settings)
    if settings.get("patches"):
        from finish import patches

        patches(work, cams, settings["patches"], p, n, data[0].extents, result)
    if settings.get("swatches"):
        from finish import ambient

        result *= 1 - 0.25 * ambient(p, n)[:, None]
    alpha = None
    if "transparent_profile" in settings:
        from material_layers import transparent_profile

        alpha = transparent_profile(
            2 * p / data[0].extents, settings["transparent_profile"], result
        )
    if "layers" in settings:
        from material_layers import project_layers

        mask = project_layers(
            work, settings["layers"], p, n, data[0].extents, result, alpha
        )
        if alpha is None and mask.min() < 255:
            alpha = mask
    atlas = np.zeros((*valid.shape, 3), "f")
    atlas[valid] = result
    if settings.get("bands") or settings.get("wrap") or settings.get("discs"):
        from wrap_texture import apply_bands

        apply_bands(work, cams, cfg, data, atlas, valid)
    if strength := settings.get("occlusion"):
        from visibility import sky_visibility

        if not 0 < strength <= 1:
            raise ValueError("遮蔽强度应在零到一之间")
        occluded = (1 - sky_visibility(data, valid)).clip(0, 1)
        atlas[valid] *= 1 - strength * occluded[:, None]
    if "weave" in settings:
        from visibility import weave

        thread = weave(p, n, settings["weave"])
        alpha = 255 * thread
        atlas[valid] *= 0.9 + 0.13 * thread[:, None]
    if "cord" in data[0].vertex_attributes:
        from layer_color import attribute_grid

        w = ease(attribute_grid(data, valid, data[0].vertex_attributes["cord"]))
        albedo = np.array(settings["cord_rgb"], "f")
        if albedo.shape != (3,) or not ((albedo >= 0) & (albedo <= 255)).all():
            raise ValueError("请给绳线指定三个有效的颜色分量")
        atlas[valid] += w[:, None] * (albedo - atlas[valid])
        if alpha is not None:
            alpha += (255 - alpha) * w
    nearest = distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    atlas[~valid] = atlas[tuple(nearest[:, ~valid])]
    atlas += 0.22 * (atlas - cv2.GaussianBlur(atlas, (0, 0), 1.1))
    if alpha is not None:
        channel = np.zeros(valid.shape, "f")
        channel[valid] = alpha
        channel[~valid] = channel[tuple(nearest[:, ~valid])]
        atlas = np.dstack((atlas, channel))
    return atlas.clip(0, 255).astype("uint8"), float(missing.mean())
