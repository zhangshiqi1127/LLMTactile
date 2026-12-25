"""在物体坐标中投影局部照片、重复纹理和透明层，不按物体名分支。"""

import cv2
import numpy as np
from finish import grain, read
from surface_color import ease
from wrap_texture import panel_map, remap


def panel_axes(row):
    """Correct a reflected camera basis. Pixel y points down, hence u × v points in."""
    axes = np.asarray(row["axes"], float)
    if "normal" in row and not row.get("allow_reflection", False):
        world = axes @ np.asarray(row.get("basis", np.eye(3)))
        if np.cross(*world) @ row["normal"][0] > 0:
            # Preserve the image vertical by default. Some bottom panels use
            # the long edge as the horizontal reference instead.
            axes = axes.copy()
            axes[row.get("flip_axis", 0)] *= -1
    return axes


def validate_layers(layers, views):
    for row in layers:
        if row.get("view") is not None:
            if row["view"] not in views:
                raise ValueError("局部贴图需要已登记的训练视角")
            panel_map(row["corners"])
            if row.get("flip_axis", 0) not in (0, 1):
                raise ValueError("镜像修正只能选择水平或垂直轴")
            if "grain" not in row:
                axes = np.asarray(row.get("axes"), float)
                if (
                    axes.shape != (2, 3)
                    or not np.isfinite(axes).all()
                    or np.linalg.matrix_rank(axes) != 2
                ):
                    raise ValueError("投影需要两个独立方向")
            elif row["grain"][0] <= 0:
                raise ValueError("纹理频率应为正")
        if (
            "reject_dark" in row
            and not 0 <= row["reject_dark"][0] < row["reject_dark"][1] <= 255
        ):
            raise ValueError("亮度窗口无效")
        if (
            "reject_gray" in row
            and not 0 <= row["reject_gray"][0] < row["reject_gray"][1] <= 255
        ):
            raise ValueError("色差窗口无效")
        if "basis" in row:
            basis = np.asarray(row["basis"], float)
            if (
                basis.shape != (3, 3)
                or not np.isfinite(basis).all()
                or np.linalg.matrix_rank(basis) != 3
            ):
                raise ValueError("分区基向量必须线性无关")
        if "normal" in row and not -1 <= row["normal"][1] < row["normal"][2] <= 1:
            raise ValueError("法向过渡范围无效")
        if "ellipsoid" in row and min(row["ellipsoid"][1]) <= 0:
            raise ValueError("椭球分区半轴应为正")
        bounds = np.asarray(row.get("bounds", [[-1] * 3, [1] * 3]), float)
        if (
            bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])
        ):
            raise ValueError("分区需要递增的三维包围盒")
        if not 0 <= row.get("mix", 1) <= 1 or row.get("feather", 0) < 0:
            raise ValueError("分区权重或羽化带无效")
        if "rgba" in row:
            color = np.asarray(row["rgba"])
            if color.shape != (4,) or not ((0 <= color) & (color <= 255)).all():
                raise ValueError("需要四个有效的 RGBA 分量")


def project_layers(work, rows, p, n, extent, colors, alpha=None):
    """Bounds and projected axes use signed half-extents. Keep alpha separate from albedo."""
    q = (2 * p / extent).astype("f")
    if alpha is None:
        alpha = np.full(len(q), 255, "f")
    for row in rows:
        low, high = np.asarray(row.get("bounds", [[-1.01] * 3, [1.01] * 3]), "f")
        local = q @ np.asarray(row["basis"], "f").T if "basis" in row else q
        edge = np.minimum(local - low, high - local).min(axis=1)
        feather = row.get("feather", 0)
        weight = ease(0.5 + edge / feather) if feather else (edge >= 0).astype("f")
        if "normal" in row:
            axis, lo, hi = row["normal"]
            weight *= ease((n @ np.array(axis, "f") - lo) / (hi - lo))
        if "ellipsoid" in row:
            center, radii = row["ellipsoid"]
            weight *= ease(
                (1 - np.linalg.norm((q - center) / radii, axis=1)) / max(feather, 1e-6)
            )
        if "cylinder" in row:
            inner, outer = row["cylinder"]
            if not 0 <= inner < outer:
                raise ValueError("同轴材质分区需要递增的非负半径")
            radius = np.linalg.norm(local[:, :2], axis=1)
            gap = outer - radius
            if inner:
                gap = np.minimum(gap, radius - inner)
            weight *= ease(0.5 + gap / max(feather, 1e-6))
        if "ring" in row:
            center, radius, band = row["ring"]
            delta = (q - center) * extent / 2
            d = np.hypot(np.hypot(delta[:, 0], delta[:, 1]) - radius, delta[:, 2])
            weight *= ease((band - d) / max(feather, 1e-6))
        weight *= row.get("mix", 1)
        use = weight > 0
        if not use.any():
            raise ValueError("外观分区没有覆盖网格，请核对坐标")
        w = weight[use, None]
        base = colors[use]
        value = base.copy()
        if "rgba" in row:
            value[:] = row["rgba"][:3]
        if "view" in row:
            im = read(work, row)
            hom = panel_map(row["corners"])
            hom[:2] *= max(im.shape) / 300
            if "grain" in row:
                frequency, contrast = row["grain"]
                t = np.float32([[1 / 120, 0, 0], [0, 1 / 120, 0], [0, 0, 1]])
                patch = cv2.warpPerspective(
                    im,
                    hom @ t,
                    (120, 120),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                )
                if "rgba" not in row:
                    value[:] = np.median(patch, axis=(0, 1))
                value += grain(patch, p[use], n[use], frequency)[:, None] * contrast
            else:
                uv = ((local[use] - low) / (high - low) - 0.5) @ panel_axes(row).astype(
                    "f"
                ).T + 0.5
                xy = cv2.perspectiveTransform(uv.clip(0, 1).reshape(-1, 1, 2), hom)[
                    :, 0
                ]
                if np.any(xy < 0) or np.any(xy >= im.shape[1::-1]):
                    raise ValueError("局部贴图超出照片")
                value = remap(im, xy)
        if "reject_dark" in row:
            lo, hi = row["reject_dark"]
            w *= ease((value.max(1, keepdims=True) - lo) / (hi - lo))
        if "reject_gray" in row:
            lo, hi = row["reject_gray"]
            w *= ease((np.ptp(value, axis=1, keepdims=True) - lo) / (hi - lo))
        if "rgba" in row:
            alpha[use] += (row["rgba"][3] - alpha[use]) * w[:, 0]
        if "tone" in row:
            target, contrast = row["tone"]
            value = np.asarray(target) + (value - np.median(value, axis=0)) * contrast
        colors[use] = base + (value - base) * w
    return alpha


def transparent_profile(q, settings, colors):
    """Remove background colour from clear walls. Preserve local embossed detail."""
    z = q[:, 2]
    neck = settings["cap_from"]
    line = settings.get("level")
    if not -1 < neck <= 1 or (line is not None and not -1 < line < neck):
        raise ValueError("液面应在瓶底与密封处之间")
    a = np.arctan2(q[:, 0], -q[:, 1])
    # Suppress low-frequency room reflections and shadow gradients along height.
    value = colors.mean(1)
    bins = np.clip(((z + 1) * 160).astype(int), 0, 319)
    avg = np.bincount(bins, value) / np.bincount(bins).clip(1)
    detail = (value - avg[bins]).clip(-20, 30)
    sparkle = (0.5 + 0.5 * np.cos(9 * a + 1.9 * z)) ** 16
    alpha = 41 + sparkle * 51 + abs(detail) * 1.7
    base = np.asarray(settings.get("tint", [162, 182, 195]))
    absorption = np.asarray(settings.get("absorption", [41, 31, 18]))
    if (
        base.shape != (3,)
        or absorption.shape != (3,)
        or not np.all((base >= absorption) & (absorption >= 0) & (base <= 255))
    ):
        raise ValueError("透明壁颜色和吸收量应为三通道有效色值")
    colors[:] = base + (sparkle * 52 + detail * 1.35)[:, None]
    if line is not None:
        wet = ease((line - z) / 0.012 + 0.5)
        # Paired glint and shadow bands at the liquid interface.
        glint = np.exp(-(((z - line) / 0.009) ** 2))
        dark = np.exp(-(((z - line + 0.017) / 0.015) ** 2))
        colors += wet[:, None] * -absorption + (glint * 87 - dark * 62)[:, None]
        alpha += wet * 41 + glint * 88 + dark * 54
    lid = ease((z - neck) * 440 + 0.5)
    ribs = ((0.5 + 0.5 * np.cos(76 * a)) ** 4) * ((z < 0.982) & (z > neck + 0.04))
    colors += (np.array([232, 231, 227]) - (ribs * 24)[:, None] - colors) * lid[:, None]
    return alpha + (255 - alpha) * lid
