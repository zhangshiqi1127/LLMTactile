"""Photo panels on lofted surfaces. Use pre-deformation coordinates at UV seams."""

import json
from itertools import pairwise

import cv2
import numpy as np
from mesh import raster
from scipy.ndimage import gaussian_filter1d
from surface_color import ease

# Image right and down in object coordinates, for each outward-facing panel.
BOX_AXES = {
    "+z": ("+y", "+x"),
    "-z": ("+y", "-x"),
    "+x": ("+y", "-z"),
    "-x": ("-y", "-z"),
    "+y": ("-x", "-z"),
    "-y": ("+x", "-z"),
}


def panel_map(corners):
    xy = np.asarray(corners, np.float32)
    if (
        xy.shape != (4, 2)
        or not np.isfinite(xy).all()
        or xy.min() < 0
        or xy.max() > 300
        or not cv2.isContourConvex(xy)
        or cv2.contourArea(xy, oriented=True) < 8
    ):
        raise ValueError("面板四角请按左上、右上、右下、左下顺序给出，长边 300")
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), xy)


def apply_faces(work, settings, data, p, n, result):
    """Rectify each printed face in 3D, avoiding double text at grazing angles."""
    axis = np.argmax(np.abs(n), axis=1)
    for face, panel in settings.get("faces", {}).items():
        i = "xyz".index(face[1])
        keep = (axis == i) & (n[:, i] * int(face[0] + "1") > 0)
        if not keep.any():
            continue
        q = p[keep] / data[0].extents
        span = np.asarray(panel.get("span", [1.0, 1.0]), float)
        if span.shape != (2,) or not np.isfinite(span).all() or min(span) <= 0:
            raise ValueError("印刷区域跨度应为两个正数")
        uv = (
            np.column_stack(
                [q[:, "xyz".index(a[1])] * int(a[0] + "1") for a in BOX_AXES[face]]
            )
            / span
            + 0.5
        )
        h = panel_map(panel["corners"])
        xy = cv2.perspectiveTransform(uv.clip(0, 1).reshape(-1, 1, 2), h)[:, 0]
        im = cv2.imread(str(work / "rgb" / (panel["view"] + ".png")))
        if (
            im is None
            or (xy * (max(im.shape) / 300) >= np.array(im.shape[1::-1]) + 1).any()
        ):
            raise ValueError("面板超出照片或照片缺失")
        result[keep] = remap(im, xy * (max(im.shape) / 300) - 0.5)[:, ::-1]


def stage(inputs, work, cfg, style):
    if not isinstance(style, dict):
        raise TypeError("appearance 需要 JSON 对象")
    from finish import validate

    sources = set(cfg["texture_views"])
    validate(style, sources - set(cfg["holdout"]))
    if (
        not 0 < style.get("opacity", 1) <= 1
        or not 0 <= style.get("roughness", 0.56) <= 1
    ):
        raise ValueError("不透明度应在 (0,1]，粗糙度应在 [0,1]")
    if "tint_rgb" in style:
        tint = np.asarray(style["tint_rgb"], float)
        if (
            tint.shape != (3,)
            or not np.isfinite(tint).all()
            or tint.min() < 0
            or tint.max() > 255
        ):
            raise ValueError("纯色材质需要三个 0 到 255 的 RGB 分量")
        if any(style.get(k) for k in ("faces", "bands", "wrap")):
            raise ValueError("纯色材质与照片面板不能混用")
    for face, panel in style.get("faces", {}).items():
        if face not in BOX_AXES or panel.get("view") not in sources - set(
            cfg["holdout"]
        ):
            raise ValueError("面板须指定有效的带符号坐标轴和训练视角")
        panel_map(panel["corners"])
    panels = style.get("wrap", [])
    keys = {panel["view"] for panel in panels}
    if keys & set(cfg["holdout"]):
        raise ValueError("不能从留出帧采样面板")
    for field in ("symmetry_sources", "trim", "weights", "min_chroma"):
        if not set(style.get(field, ())) <= sources:
            raise ValueError(f"{field} 中存在未登记的训练视角")
    if not set(style.get("extra", [])) <= keys - sources:
        raise ValueError("额外帧需要对应贴图面板")
    for panel in panels:
        if (
            panel["view"] not in sources
            and "curves" not in panel
            and "rails" not in panel
        ):
            raise ValueError("没有配准相机的面板必须提供边界曲线")
        if "rails" in panel:
            if (
                "curves" in panel
                or len(panel["rails"]) < 2
                or len(panel.get("image_size", [])) != 2
                or min(panel["image_size"]) <= 0
            ):
                raise ValueError("展开贴图需要照片尺寸及至少两条截面线")
            for _, coords in panel["rails"]:
                array = np.asarray(coords, float)
                if (
                    array.ndim != 2
                    or array.shape[1] != 2
                    or len(array) < 2
                    or not np.isfinite(array).all()
                ):
                    raise ValueError("截面线需要至少两个二维坐标")
        a, b = panel["longitude"]
        if (
            not 0 < b - a <= 360
            or min(panel.get("feather", 0), panel.get("edge", 0)) < 0
        ):
            raise ValueError("面板角度跨度或羽化宽度无效")
    for part in [*style.get("bands", []), *panels]:
        lo, hi = part["height"]
        if not hi > lo:
            raise ValueError("贴图高度区间须递增")
    if any(not 0 < x < 100 for x in style.get("trim", {}).values()) or any(
        not 0 <= x <= 100 for x in style.get("weights", {}).values()
    ):
        raise ValueError("请检查贴图权重或边缘裁切系数")
    folder = work / "material"
    folder.mkdir(exist_ok=True)
    cap = None
    sources = []
    try:
        for k in sorted(keys):
            if not (k.startswith("v") and k[1:].isdigit()):
                if k not in cfg["texture_views"]:
                    raise ValueError("未登记的贴图相机")
                continue
            i = int(k[1:])
            if i % 2 or (
                k not in cfg["texture_views"] and k not in style.get("extra", [])
            ):
                raise ValueError("仅允许已登记的偶数训练帧")
            if cap is None:
                cap = cv2.VideoCapture(str(inputs / cfg["video"]))
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                raise ValueError("无法定位原始视频帧")
            ok, im = cap.read()
            if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i + 1:
                raise ValueError("视频帧定位不一致")
            if not ok or not cv2.imwrite(str(folder / f"{k}.png"), im):
                raise ValueError("面板视频帧读取失败")
            sources.append(k)
    finally:
        if cap is not None:
            cap.release()
    cfg["panel_frames"] = sources
    cfg["appearance"] = style


def chart_coordinates(data, shape, valid, profile):
    m, _, tri, uv, _ = data
    count = (len(m.vertices) - 2) // len(profile)
    if (
        count * len(profile) + 2 != len(m.vertices)
        or count < 3
        or profile.shape[1] != 2
    ):
        raise ValueError("环形贴图要求圆形截面与网格索引顺序一致")
    angle = np.arange(count) * 2 * np.pi / count
    rz = np.repeat(profile, count, axis=0)
    ring = np.tile(angle, len(profile))
    height, radius = rz.T
    # Parameterize the undeformed solid itself, never interpolate across atan2's branch cut.
    local = np.column_stack([radius * np.cos(ring), radius * np.sin(ring), height])
    local = np.vstack([local, [0, 0, profile[0, 0]], [0, 0, profile[-1, 0]]])
    h, w = shape
    uv3 = np.c_[uv * [w, h], np.ones(len(uv))]
    attrs = []
    for off in [0, 1]:
        _, vals = raster(
            uv3, tri, m.faces, np.ascontiguousarray(local[:, off : off + 2]), h, w, True
        )
        attrs.append(vals[valid])
    x, y = attrs[0].T
    return np.rad2deg(np.arctan2(x, -y)), attrs[1][:, 1], np.hypot(x, y)


def bands(rgb, z, settings):
    # Integrate the observed reflectance around nearly uniform rings, ignoring outliers.
    def median_line(lo, hi, blur, axis):
        ix = np.where((z >= lo) & (z <= hi))[0]
        if not len(ix):
            raise ValueError("材质区段没有有效的纹理采样")
        num = 288
        u = (z[ix] - lo) * (num - 1) / (hi - lo)
        group = np.rint(u).astype(int)
        order = np.argsort(group)
        ends = np.bincount(group, minlength=num).cumsum()
        bins = np.where(np.diff(np.r_[0, ends]) > 0)[0]
        med = np.stack(
            [
                np.median(rgb[ix[order[ends[j - 1] if j else 0 : ends[j]]]], axis=0)
                for j in bins
            ]
        )
        line = np.stack([np.interp(np.arange(num), bins, v) for v in med.T], axis=1)
        line = gaussian_filter1d(line, blur, axis=0, mode="nearest")
        at = (axis - lo) * (num - 1) / (hi - lo)
        return np.stack([np.interp(at, np.arange(num), v) for v in line.T], axis=1)

    for spec in settings:
        lo, hi = spec["height"]
        use = (z >= lo) & (z < hi)
        if not use.any():
            continue
        ref = median_line(
            *spec.get("reference", [lo, hi]), spec.get("sigma", 14), z[use]
        )
        base = rgb[use]
        delta = base - ref
        result = ref * spec.get("gain", 1.0) + spec.get("detail", 0.1) * np.clip(
            delta, -spec.get("clip", 35.0), spec.get("clip", 35.0)
        )
        rgb[use] = result


def strip_xyz(data, profile, lon, z):
    # Locate a calibrated view's unwrapped panel on the mesh without changing its shape.
    rings = np.asarray(data[0].vertices[:-2]).reshape(len(profile), -1, 3)
    n = rings.shape[1]
    idx = (lon / 360 - 0.25) * n
    left = np.floor(idx).astype(int) % n
    right = (left + 1) % n
    u = (idx % 1)[:, None]
    top = profile[:, 0].argmax() + 1
    row = np.interp(z, profile[:top, 0], np.arange(top)).clip(0, top - 1.000001)
    j = row.astype(int)
    t = (row - j)[:, None]
    return ((1 - t) * rings[j, left] + t * rings[j + 1, left]) * (1 - u) + (
        (1 - t) * rings[j, right] + t * rings[j + 1, right]
    ) * u


def remap(im, px):
    uv = np.pad(px, ((0, (-len(px)) % 1024), (0, 0))).reshape(-1, 1024, 2).astype("f")
    out = cv2.remap(im, uv, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, *im.shape[2:])[: len(px)]


def curve(points, t):
    from scipy.interpolate import CubicSpline

    return CubicSpline(np.linspace(0, 1, len(points)), points)(t)


def rail_xy(panel, u, v):
    """Piecewise curved outlines at known heights correct foreshortening."""
    levels, rows = zip(*panel["rails"])
    if (
        len(levels) < 2
        or levels[0] != 0
        or levels[-1] != 1
        or np.any(np.diff(levels) <= 0)
    ):
        raise ValueError("展开曲线由顶到底应从 0 递增到 1")
    out = np.empty((len(v), 2), "f")
    for j, (a, b) in enumerate(pairwise(levels)):
        use = (v >= a if j else True) & (v < b if j < len(rows) - 2 else True)
        if np.any(use):
            t = ((v[use] - a) / (b - a))[:, None]
            out[use] = curve(rows[j], u[use]) * (1 - t) + curve(rows[j + 1], u[use]) * t
    return out


def apply_bands(work, cams, cfg, data, atlas, valid):
    style = cfg["appearance"]
    profile = np.asarray(
        json.loads((work.parent / "reconstruction.json").read_text()).get(
            "sections", []
        )
    )
    if profile.ndim != 2 or profile.shape[1] != 2:
        raise ValueError("环向贴图要求圆形截面")
    if style.get("wrap") and np.any(
        np.diff(profile[: profile[:, 0].argmax() + 1, 0]) < 0
    ):
        raise ValueError("圆筒侧面的截面高度应递增")
    angle, z, radius = chart_coordinates(data, valid.shape, valid, profile)
    rgb = atlas[valid]
    bands(rgb, z, style.get("bands", []))
    blend = style.get("normalize_wrap", False)
    if blend:
        total = np.zeros_like(rgb)
        support = np.zeros(len(rgb), "f")
    for panel in style.get("wrap", []):
        k = panel["view"]
        if k in cfg["holdout"]:
            raise ValueError("留出视角不可用于贴图")
        lo, hi = panel["longitude"]
        bottom, top = panel["height"]
        feather = panel.get("feather", 0)
        dz = panel.get("edge", 0)
        a = (angle - lo + 180 - (hi - lo) / 2) % 360 - 180 + (hi - lo) / 2
        keep = (
            (a >= -feather)
            & (a < hi - lo + feather)
            & (z >= bottom - dz)
            & (z < top + dz)
        )
        if not keep.any():
            continue
        u = a[keep] / (hi - lo)
        v = (top - z[keep]) / (top - bottom)
        original = work / f"material/{k}.png"
        im = cv2.imread(str(original if k.startswith("v") else work / f"rgb/{k}.png"))
        if im is None:
            raise ValueError("面板源图缺失")
        if "rails" in panel:
            xy = rail_xy(panel, u, v)
            xy *= np.array(im.shape[1::-1]) / panel["image_size"]
        elif "curves" in panel:
            first, last = panel["curves"]
            xy = curve(first, u) * (1 - v[:, None]) + curve(last, u) * v[:, None]
            xy *= np.array(im.shape[1::-1]) / panel["image_size"]
        else:
            cam = cams[k]
            base = np.rad2deg(np.arctan2(cam.C[0], -cam.C[1]))
            left, right = panel["source_angles"]
            sz = panel.get("source_height", [bottom, top])
            xyz = strip_xyz(
                data,
                profile,
                base + left + (right - left) * u,
                sz[1] + (sz[0] - sz[1]) * v,
            )
            size = cv2.imread(str(work / f"masks/{k}.png"), 0).shape
            xy = cam.project(xyz) * np.array(im.shape[1::-1]) / size[::-1] - 0.5
        if panel.get("sharpen"):
            s = panel["sharpen"]
            im = cv2.addWeighted(im, 1 + s, cv2.GaussianBlur(im, (0, 0), 1.6), -s, 0)
        colors = remap(im, xy)[:, ::-1].astype("f")
        if panel.get("white"):
            white = np.percentile(colors, 91, axis=0)
            colors *= np.clip(np.array(panel["white"]) / white.clip(1), 0.8, 1.6)
        colors *= np.asarray(panel.get("gain", 1.0), "f")
        if "ink_rgb" in style:
            from finish import balance_ink

            colors = balance_ink(colors, style["ink_rgb"])
        if panel.get("smooth"):
            # Low-detail reflective panels are better represented by their diffuse colour.
            detail = 0.38 if panel["smooth"] is True else float(panel["smooth"])
            colors = colors * detail + np.median(colors, axis=0) * (1 - detail)
        weight = np.ones(len(colors), "f")
        if feather:
            weight *= ease(0.5 + np.minimum(u, 1 - u) * (hi - lo) / (2 * feather))
        if dz:
            weight *= ease(0.5 + np.minimum(v, 1 - v) * (top - bottom) / (2 * dz))
        if blend:
            total[keep] += colors * weight[:, None]
            support[keep] += weight
        else:
            rgb[keep] += (colors - rgb[keep]) * weight[:, None]
    if blend:
        rgb += (total / support.clip(1e-6)[:, None] - rgb) * ease(support / 0.65)[
            :, None
        ]
    if style.get("discs"):
        from finish import discs

        discs(work, style, data, valid, profile, angle, radius, rgb)
    atlas[valid] = rgb
