"""Resolve local shape details on a fitted mesh with shared UV topology."""

import cv2
import numpy as np
from export import geometry_check
from guided import rescale
from surface_color import ease


def impression(work, panel, views, q, depth):
    """Approximate shallow, unpainted relief from a rectified training panel."""
    from wrap_texture import panel_map, remap

    key = panel["view"]
    if key not in views:
        raise ValueError("浮雕只能用已登记的训练面板")
    im = cv2.imread(str(work / "rgb" / (key + ".png")), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError("浮雕面板照片缺失")
    h = panel_map(panel["corners"])
    h[:2] *= max(im.shape) / 300
    # +Z uses (+Y,+X) as image axes. Suppress large illumination gradients,
    # speculars, and the silhouette, which can contain table pixels.
    uv = (q[:, [1, 0]] * 0.5 + 0.5).astype("f")
    xy = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), h)[:, 0]
    if (xy < 0).any() or (xy >= im.shape[1::-1]).any():
        raise ValueError("浮雕取样超出照片")
    sigma = max(im.shape) / 570
    src = im.astype("f")
    band = cv2.GaussianBlur(src, (0, 0), sigma) - cv2.GaussianBlur(
        src, (0, 0), 6 * sigma
    )
    contrast = remap(band, xy)
    return np.tanh(contrast / 17) * depth * ease((0.96 - abs(q[:, :2]).max(1)) / 0.14)


def refine(mesh, guide, work, views):
    """Move shared vertices, independent of UV seams. All lengths use half-extents."""
    opt = guide["sculpt"]
    steps = opt.get("subdivide", 1)
    if (
        type(steps) is not int
        or not 0 <= steps <= 3
        or len(mesh.faces) * 4**steps > 185000
    ):
        raise ValueError("检查局部细化次数或面数")
    size = mesh.extents.copy()
    for _ in range(steps):
        mesh = mesh.subdivide()
    q = 2 * mesh.vertices / size
    x, y, z = q.T.copy()
    height = np.zeros(len(x))
    if "impression" in opt:
        depth = opt["impression"]
        if not 0 < depth <= 0.25:
            raise ValueError("浮雕相对深度超出范围")
        height += impression(work, guide["appearance"]["faces"]["+z"], views, q, depth)
    # Rounded grooves, ribs, recesses and local domes share the same support.
    for row in opt.get("stamps", []):
        cx, cy, rx, ry, power, amount = row[:6]
        face = row[6] if len(row) == 7 else "+z"
        if len(row) not in (6, 7) or face not in ("+z", "-z", "+x", "-x", "+y", "-y"):
            raise ValueError("压纹需要有效的作用面")
        axis = "xyz".index(face[1])
        sign = 1 if face[0] == "+" else -1
        u, v = np.delete(np.stack([x, y, z]), axis, axis=0)
        w = sign * (x, y, z)[axis]
        if min(rx, ry) <= 0 or not 1 <= power <= 12 or abs(amount) > 0.4:
            raise ValueError("检查压纹范围和高度")
        d = ((abs(u - cx) / rx) ** power + (abs(v - cy) / ry) ** power) ** (1 / power)
        q[:, axis] += sign * amount * ease(1 - d * d) * ease((w - 0.14) / 0.62)
    if "teeth" in opt:
        nx, ny, depth = opt["teeth"]
        if not 2 <= min(nx, ny) <= max(nx, ny) <= 64 or not 0 < depth <= 0.06:
            raise ValueError("检查齿数和齿深")
        for i, k in enumerate([ny, nx]):
            gate = ease((abs(q[:, i]) - 0.74) / 0.26)
            wave = (0.5 + 0.5 * np.cos(k * np.pi * q[:, 1 - i])) ** 2
            q[:, i] *= 1 - depth * gate * wave * size[:2].min() / size[i]
    if "wrinkle" in opt:
        amp = opt["wrinkle"]
        if not 0 < amp < 0.1:
            raise ValueError("折纹幅度超出范围")
        # Longitudinal creases gather at the two end folds.
        end = amp * (0.14 + 0.86 * abs(x) ** 4)
        q[:, 2] += (
            end * z * (0.62 * np.sin(y * 21 + x * 5) + 0.41 * np.sin(y * 11 - x * 6))
        )
        q[:, 1] += (
            end * y * (0.36 * np.sin(10 * z + 2 * x) + 0.28 * np.sin(8 * x - 4 * z))
        )
        q[:, 0] += end * x * (0.27 * np.sin(7 * z - 2 * y) + 0.24 * np.sin(6 * y))
    q[:, 2] += height * ease((z - 0.14) / 0.62)
    # Exact coplanar midpoint subdivisions become ambiguous at float32 precision.
    q += np.random.default_rng(2026).uniform(-5e-6, 5e-6, q.shape)
    mesh.vertices = rescale(q * size, size)
    geometry_check(mesh, expected_handles=guide.get("expected_handles", 0))
    return mesh
