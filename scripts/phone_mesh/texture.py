"""Visibility-tested photography projected into one UV atlas (RGB, includes residual light)."""

import cv2
import numpy as np
from mesh import eval_grid, project_mesh
from registration import unit
from scipy.ndimage import distance_transform_edt


def blurred(arr, sigma):
    pad = int(3 * sigma + 1)
    wrapped = np.concatenate((arr[:, -pad:], arr, arr[:, :pad]), axis=1)
    return cv2.GaussianBlur(wrapped, (0, 0), sigma)[:, pad:-pad]


def balance(rgb, mask, target):
    """Learn the exposure reference from the capture, independent of the skin hue."""
    w = rgb.shape[1]
    high = rgb.max(2)
    low = rgb.min(2)
    valid = mask > 0
    mid = max(float(np.median(high[valid])), 8)
    dark = float(np.median(low[valid]))
    baseline = cv2.GaussianBlur(high, (0, 0), w * 0.035)
    gain = np.clip(target / mid, 0.64, 2.05) * (
        1 + 0.68 * np.clip(1 - baseline / mid, -0.31, 0.27)
    )
    excess = low - dark
    glare = np.clip((excess - 0.1 * mid) / (0.34 * mid), 0, 1) * np.clip(
        (high / mid - 0.82) / 0.2, 0, 1
    )
    # Restore clipped reflections from their neighbourhood in bright, neutral patches.
    # Keep the edges of genuinely multicoloured markings.
    weights = np.maximum(1 - glare, 0.04) * valid
    local = cv2.GaussianBlur(rgb * weights[:, :, None], (0, 0), w * 0.005)
    local /= np.maximum(cv2.GaussianBlur(weights, (0, 0), w * 0.005)[:, :, None], 0.01)
    blend = glare * np.clip((high - mid * 0.93) / (0.1 * mid), 0, 1)
    rgb = (rgb + (local - rgb) * blend[:, :, None]) * gain[:, :, None]
    # Attenuate broad lighting gradients more strongly on uniformly coloured surfaces.
    if dark < mid * 0.14:
        mean = cv2.GaussianBlur(rgb, (0, 0), w * 0.044)
        reference = np.median(rgb[valid][::16], axis=0)
        rgb += 0.58 * np.clip(reference - mean, -36, 36)
    return rgb.clip(0, 255).astype("f"), cv2.GaussianBlur(glare, (0, 0), w * 0.007)


def compensate(rgb, mask, target):
    """Match broad colour and illumination while preserving local markings.

    Estimate low frequencies at reduced resolution; exclude the background
    from the illumination estimate, particularly near the occluding boundary.
    """
    h, w = mask.shape
    scale = 300 / max(h, w)
    m = (mask > 0).astype("f")
    small = cv2.resize(
        rgb * m[:, :, None], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    alpha = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    level = np.median(small[alpha > 0.99], axis=0).clip(8, None)
    gain = np.clip(target / level, 0.52, 2.6)
    ref = cv2.GaussianBlur(small, (0, 0), 12) / cv2.GaussianBlur(alpha, (0, 0), 12)[
        :, :, None
    ].clip(0.01)
    diffuse = cv2.resize(np.clip(level / ref.clip(10), 0.77, 1.38), (w, h))
    glare = np.clip(
        (small.min(2) - level.min() - 0.12 * level.max()) / (0.32 * level.max()), 0, 1
    )
    glare = cv2.resize(cv2.GaussianBlur(glare, (0, 0), 2), (w, h))
    result = rgb * gain.astype("f") * (0.34 + 0.66 * diffuse)
    return result.clip(0, 255).astype("f"), glare


def project_view(work, data, cam, p, n, target=None, guided=False, uniform=False):
    name = cam.name
    photo = name.startswith("p")
    rgb = cv2.imread(str(work / f"rgb/{name}.png"))[:, :, ::-1].astype(np.float32)
    mask = cv2.imread(str(work / f"masks/{name}.png"), 0)
    depth, _ = project_mesh(data, cam, *mask.shape)
    margin = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    _h, w = mask.shape
    margin = np.minimum(margin, np.minimum(np.arange(w), w - 1 - np.arange(w))).astype(
        np.float32
    )
    if guided:
        # Preserve the hues and contrast of multicoloured packaging and labels.
        # Estimate exposure from the bright quantile to keep black/white print intact.
        level = np.percentile(rgb[mask > 0].max(1), 88)
        if uniform:
            reference = np.percentile(rgb[mask > 0].max(1), 65)
            rgb *= np.clip(target / max(10, reference), 0.83, 1.9)
            # Compensate only dark lighting gradients; preserve print and seams.
            low = cv2.resize(rgb.max(2), (150, 150), interpolation=cv2.INTER_AREA)
            fg = cv2.resize(
                (mask > 0).astype("f"), (150, 150), interpolation=cv2.INTER_AREA
            )
            base = cv2.GaussianBlur(low * fg, (0, 0), 5) / cv2.GaussianBlur(
                fg, (0, 0), 5
            ).clip(0.01)
            rgb *= cv2.resize((target / base.clip(12)).clip(0.99, 1.31), (w, _h))[
                :, :, None
            ]
        elif not photo:
            rgb *= np.clip(target / max(10, level), 0.82, 1.23)
        glare = np.zeros_like(mask, dtype="f")
    elif isinstance(target, np.ndarray):
        rgb, glare = compensate(rgb, mask, target)
    elif target is not None:
        rgb, glare = balance(rgb, mask, target)
    else:
        mid = np.median(rgb[mask > 0, 0])
        gain = np.clip((208.0 / mid) ** 0.9, 0.84, 1.68)
        # Reduce large-scale exposure variation. Preserve texture and the dark calyx.
        red = rgb[:, :, 0]
        ref = cv2.GaussianBlur(red, (0, 0), w * 0.032)
        correction = (1 + 0.56 * np.clip((mid - ref) / mid, -0.27, 0.35)) * gain
        rgb = rgb * correction[:, :, None]
        if not photo:
            rgb = (rgb - 105) * 1.10 + 105
        rgb = rgb.clip(0, 255)
        # Blur the highlight probability before weighting, so speckles are not
        # selectively erased and specular edges do not create hard seams.
        glare = np.clip((rgb[:, :, 2] - 88) / 60, 0, 1) * np.clip(
            (red - 177) / 60, 0, 1
        )
        glare = cv2.GaussianBlur(glare, (0, 0), w * 0.009)
    if not photo:
        rgb = cv2.addWeighted(rgb, 1.52, cv2.GaussianBlur(rgb, (0, 0), 2.4), -0.52, 0)
    quality = (0.003 + 0.997 * (1 - glare) ** 3) * np.clip((margin - 5) / 22, 0, 1)
    if guided:
        quality = np.clip((margin - 1.5) / max(3.0, 0.012 * max(mask.shape)), 0, 1)
    q = (p - cam.C.astype("f")) @ cam.R.T.astype("f")
    z = q[:, :, 2]
    uv = q[:, :, :2] / z[:, :, None] * np.float32(cam.K[0, 0]) + (
        cam.K[:2, 2] - 0.5
    ).astype("f")
    sample = lambda a: cv2.remap(
        a, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    visible = abs(sample(depth) - z) < 0.014
    cos = np.maximum(0, np.sum(n * unit(cam.C.astype("f") - p), axis=2))
    quality_visible = sample(quality) * visible
    density = np.float32(cam.K[0, 0]) / z / 400
    if isinstance(target, np.ndarray):
        # All views vote on broad markings regardless of their pixel count.
        # Keep the high-resolution advantage only in the detail band.
        base = quality_visible * cos**4.3
        fine = quality_visible * cos ** (3 if photo else 4.3) * density
        if photo:
            fine *= 2.9
        return sample(rgb), base, fine**3
    if guided:
        return sample(rgb), quality_visible * cos**4.5
    confidence = quality_visible * cos**3.5 * density**1.1
    if target is not None:
        confidence *= cos**0.8 * (2.9 if photo else 1.0)
    return sample(rgb), confidence


def bake(work, cams, config, data, width, release=False):
    if "appearance" in config and not config.get("alignment_preview"):
        from surface_color import continuous

        if config.get("geometry") not in ("guided", "outline") or (
            release and config.get("release_extra_photos")
        ):
            raise ValueError("表面贴图需要使用辅助拟合的训练视角")
        return continuous(work, cams, config, data, width)
    height = width // 2
    if config.get("geometry") == "sweep":
        height, width = width, height
    if data[-1] is None:
        from mesh import chart_grid

        p, n, valid = chart_grid(data, height, width)
    else:
        p, n = eval_grid(data, height, width)
        valid = np.ones((height, width), bool)
    total = np.zeros_like(p)
    detail = np.zeros_like(p)
    sum_w = np.zeros((height, width), np.float32)
    sum_d = sum_w.copy()
    views = config["texture_views"]
    if set(views) & set(config["holdout"]):
        raise ValueError("Test image in training atlas")
    if release:
        views = views + config["release_extra_photos"]
    target = None
    if config.get("method") == "orbit":
        levels = []
        for key in views:
            if key.startswith("p"):
                im = cv2.imread(str(work / f"rgb/{key}.png"))[::6, ::6]
                mask = cv2.imread(str(work / f"masks/{key}.png"), 0)[::6, ::6]
                if config.get("triaxial"):
                    levels.append(np.median(im[mask > 0][:, ::-1], axis=0))
                else:
                    levels.append(np.median(im[mask > 0].max(1)))
        if levels and config.get("triaxial"):
            target = np.median(levels, axis=0) * 0.91
        else:
            target = float(np.median(levels)) * 0.965 if levels else 185.0
    guided = config.get("geometry") in ("guided", "outline")
    if guided:
        target = float(
            np.clip(target * (1.01 if config.get("uniform_light") else 1.09), 100, 235)
        )
    for name in views:
        projection = project_view(
            work, data, cams[name], p, n, target, guided, config.get("uniform_light")
        )
        if isinstance(target, np.ndarray):
            rgb, w, high_w = projection
        else:
            rgb, w = projection
            if guided:
                w *= config["texture_weights"][name]
                w[w < 0.00008] = 0
            high_w = w**3 if target is None else w**4
        total += w[:, :, None] * rgb
        sum_w += w
        detail += high_w[:, :, None] * rgb
        sum_d += high_w
    empty = sum_w < 1e-6
    empty |= ~valid
    if empty.all():
        raise ValueError("所有贴图像素均缺少观测，请检查轮廓与相机配准。")
    total /= np.maximum(sum_w[:, :, None], 1e-14)
    detail /= np.maximum(sum_d[:, :, None], 1e-24)
    detail[sum_d < 1e-22] = total[sum_d < 1e-22]
    if guided and config.get("alignment_preview"):
        return detail.clip(0, 255).astype("uint8"), float(empty[valid].mean())
    if guided:
        return finish_charts(
            total, detail, p, n, valid, empty, config.get("mirror", [])
        )
    if config.get("radial_fill") and empty.any() and valid.all():
        from surface_color import surface_mix

        # On an equirectangular chart a nearest-pixel fill produces long streaks
        # at the poles and seam. Blend only missing or weakly observed texels.
        weight = sum_w.ravel() / max(float(sum_w.max()), 1e-6)
        weight[empty.ravel()] = 0
        filled = surface_mix(
            p.reshape(-1, 3), total.reshape(-1, 3), detail.reshape(-1, 3), weight, False
        )
        detail[:] = filled.reshape(detail.shape)
        total[empty] = detail[empty]
    elif empty.any():
        nearest = distance_transform_edt(
            empty, return_distances=False, return_indices=True
        )
        for x in [total, detail]:
            x[empty] = x[tuple(nearest[:, empty])]
    if config.get("geometry") == "sweep":
        # Smooth nearest-colour extension progressively inside unobserved caps.
        dist = cv2.distanceTransform(empty.astype("uint8"), cv2.DIST_L2, 3)
        for level in [2, 4, 8, 16, 32, 64]:
            idx = dist >= level
            if not idx.any():
                break
            for x in [total, detail]:
                small = cv2.resize(
                    x, None, fx=1 / level, fy=1 / level, interpolation=cv2.INTER_AREA
                )
                x[idx] = cv2.resize(blurred(small, 1), (width, height))[idx]
    if target is not None:
        # A second, broader band softens exposure transitions in low-confidence regions.
        sigma = 0.00115 if isinstance(target, np.ndarray) else 0.0028
        atlas = detail + blurred(total - detail, width * sigma)

        def broad(arr, sigma):
            small = cv2.resize(
                arr, (512, round(512 * height / width)), interpolation=cv2.INTER_AREA
            )
            return cv2.resize(
                blurred(small, sigma * 512),
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )

        atlas += 0.6 * (broad(total, 0.013) - broad(total, 0.005))
    else:
        atlas = detail + blurred(total - detail, width * 0.004)
    atlas += 0.32 * (atlas - blurred(atlas, width * 0.00135))
    if not data[-1]:
        return np.clip(atlas, 0, 255).astype(np.uint8), float(empty[valid].mean())
    # Suppress stretched dark slivers near the stem. Colors approximated from the cut and bark.
    frac = np.arange(height)[:, None] / height / data[-1]
    a = np.arange(width)[None, :] * 2 * np.pi / width
    bark = (
        np.array([83, 48, 22])
        + ((4 * np.sin(15 * a) + 6 * np.cos(4 * a)) + np.zeros_like(frac))[:, :, None]
    )
    cut = (
        np.array([176, 140, 95])
        + (3 * np.sin(22 * a) + np.zeros_like(frac))[:, :, None]
    )
    stem = np.where((frac < 0.23)[:, :, None], cut, bark)
    w = np.clip((1.02 - frac) * 12, 0, 1)[:, :, None]
    atlas = atlas * (1 - w) + stem * w
    filled = float(empty[frac[:, 0] >= 1.02].mean())
    print("nearest-filled fraction of body UV pixels", filled)
    return np.clip(atlas, 0, 255).astype(np.uint8), filled


def finish_charts(total, detail, p, n, valid, empty, mirror):
    """Fill gaps on the surface before UV padding. Never copy across atlas islands."""
    from scipy.spatial import cKDTree

    missing = valid & empty
    atlas = detail * 0.90 + total * 0.10
    if missing.any():
        src = np.flatnonzero((~empty).ravel())
        src = src[:: max(1, len(src) // 350000)]
        points = p.reshape(-1, 3)[src]
        normals = n.reshape(-1, 3)[src]
        colors = atlas.reshape(-1, 3)[src]
        tree = cKDTree(np.column_stack((points, normals * 0.057)))
        dst = np.flatnonzero(missing.ravel())
        for i in range(0, len(dst), 32000):
            idx = dst[i : i + 32000]
            x = p.reshape(-1, 3)[idx]
            normal = n.reshape(-1, 3)[idx]
            scaled = np.column_stack((x, normal * 0.057))
            dist, ids = tree.query(
                scaled, k=np.arange(1, min(9, len(src)) + 1), workers=2
            )
            if mirror:
                # Optional material symmetry, only within previously unobserved regions.
                sign = np.ones(3)
                sign[mirror] = -1.0
                flipped = scaled * np.tile(sign, 2)
                d, j = tree.query(
                    flipped, k=np.arange(1, min(9, len(src)) + 1), workers=2
                )
                use = d[:, 0] + 0.015 < dist[:, 0]
                dist[use], ids[use] = d[use], j[use]
            weight = 1 / (0.0015 + dist) ** 2
            atlas.reshape(-1, 3)[idx] = (weight[:, :, None] * colors[ids]).sum(
                1
            ) / weight.sum(1)[:, None]
    fill = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    atlas[~valid] = atlas[tuple(fill[:, ~valid])]
    atlas += 0.27 * (atlas - cv2.GaussianBlur(atlas, (0, 0), 1.18))
    return atlas.clip(0, 255).astype("uint8"), float(missing.sum() / valid.sum())
