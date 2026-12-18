"""Keep the two sides of thin materials separate while filling texture gaps."""

import cv2
import numpy as np
from mesh import raster
from surface_color import ease, surface_mix


def layers(data, valid, settings):
    """Recover construction rings by interpolation on the same UV triangles."""
    m, _, tri, uv, _ = data
    h, w = valid.shape
    sheet = "sheet" in settings
    from templates import SHEET_RINGS, VESSEL_RINGS

    rings = SHEET_RINGS if sheet else VESSEL_RINGS
    n = (len(m.vertices) - 2) // rings
    if n * rings + 2 != len(m.vertices) or n < 3:
        raise ValueError("薄壁网格索引与贴图配置不符")
    coords = np.r_[np.repeat(np.arange(rings), n), 0, rings - 1]
    xy = np.c_[uv * [w, h], np.ones(len(uv))]
    _, rows = raster(xy, tri, m.faces, np.c_[coords, coords].astype(float), h, w, True)
    row = rows[valid, 0]
    if sheet:
        return (row >= rings // 2).astype(np.uint8)
    # Underside, exterior wall, flange, inner wall and floor.
    ids = np.searchsorted([4, 15, 20, 31], row).astype(np.uint8)
    # The lip faces down until the outermost edge. Give it its own color field.
    ids[(row > 15) & (row < 17.5)] = 5
    return ids


def color_centers(work, settings):
    sources = settings.get("shell") or {k: "sheet" for k in settings["sheet"]}
    colors = {}
    for k, part in sources.items():
        if k[0] != "p":
            continue
        im = cv2.imread(str(work / f"rgb/{k}.png"))[::4, ::4, ::-1]
        mask = cv2.imread(str(work / f"masks/{k}.png"), 0)[::4, ::4]
        colors.setdefault(part, []).append(np.median(im[mask > 0], 0))
    needed = {"sheet"} if "sheet" in settings else {"inside", "side", "base"}
    if not needed <= colors.keys():
        raise ValueError("薄壁材质缺少必要的照片来源")
    return {k: np.median(v, 0).astype("f") for k, v in colors.items()}


def condition(k, rgb, w, parts, settings, centers, neighborhood=None):
    if "sheet" in settings:
        front, back = settings["sheet"]
        wanted = 0 if k == back else 1
        w[parts != wanted] = 0
        sample = rgb[::9][w[::9] > 0.03]
        if not len(sample):
            return
        source = np.percentile(sample, 57, axis=0)
        target = centers["sheet"] * 0.956
        # Gate low-frequency illumination only, retaining local dark texture.
        local = rgb if neighborhood is None else neighborhood
        value = local.mean(1) / max(20, source.mean())
        w *= ease((value - 0.78) / 0.13)
        if np.ptp(source) > 18:
            # Reject neutral pixels leaking in from the table at a thin rim.
            chroma = np.ptp(local, axis=1) / max(1, np.ptp(source))
            w *= ease((chroma - 0.52) / 0.27) * ease((1.84 - chroma) / 0.44)
        if k not in (front, back):
            w *= 0.5
        rgb *= np.clip(target / source.clip(10), 0.68, 2.45)
        return
    role = settings["shell"][k]
    inner = centers.get("oblique", centers["inside"])
    outer = centers["side"]
    base = centers["base"]
    if role == "side":
        w[parts != 1] = 0
        ref = outer
    elif role == "base":
        w[(parts != 0) & (parts != 5)] = 0
        ref = base
    elif role in ("inside", "oblique"):
        w[parts < 2] = 0
        w[parts == 2] *= 2.0
        ref = inner
    else:
        raise ValueError("未知的薄壁材质分区")
    src = rgb[::8][w[::8] > 0.045]
    if len(src) < 16:
        w[:] = 0
        return
    median = np.median(src, 0).clip(10)
    lum = rgb.mean(1) / median.mean()
    # Trim projected highlights, table fragments, and dark foreign material.
    w *= ease((lum - 0.42) / 0.31) * ease((1.88 - lum) / 0.52)
    rgb *= np.clip(ref / median, 0.64, 2.5)
    if role == "base":
        w *= ease((lum - 0.68) / 0.22)
    if role == "side":
        w *= ease((1.40 - lum) / 0.22) * ease((lum - 0.54) / 0.28)
    if role in ("oblique", "inside"):
        w *= ease((lum - 0.68) / 0.20)
        if np.ptp(outer) > np.ptp(inner) + 10:
            w *= ease((0.26 - np.ptp(rgb, axis=1) / rgb.mean(1).clip(12)) / 0.15)
    if k[0] == "v":
        w *= 0.34
    if role == "inside":
        w[parts == 3] *= 2.2


def complete(p, total, detail, mass, parts, settings, centers):
    out = np.empty_like(total)
    if "sheet" in settings:
        defaults = [centers["sheet"]] * 2
    else:
        inner = centers.get("oblique", centers["inside"])
        defaults = [
            centers["base"],
            centers["side"],
            inner,
            inner,
            inner,
            centers["base"],
        ]
    for code, default in enumerate(defaults):
        use = parts == code
        if not use.any():
            continue
        if (mass[use] > 0.004).sum() < 8:
            out[use] = default
            continue
        out[use] = surface_mix(p[use], total[use], detail[use], mass[use], False)
    return out
