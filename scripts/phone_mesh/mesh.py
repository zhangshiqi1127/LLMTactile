"""Mesh sampling, explicit stem rings and a small CPU z-buffer."""

import cv2
import numpy as np
import trimesh
from numba import njit
from registration import unit
from shape import Surface, grid


def mesh(param, tip, w=224, h=144, stem=True):
    """One shared pole and one vertex per longitude. UV splits are for rendering only."""
    if np.ndim(param) == 2:
        from sweep import rings

        w = 96
        h = len(param) - 1
        stem_rows = 0
        pts = rings(param, w)
    elif stem:
        stem_rows = 10
        u, v = grid(w, h + 1 - stem_rows)
        v = 0.021 + (1 - 0.021) * v
        points = Surface().sample(u, v, param).reshape(-1, w, 3)
        center = points[0].mean(axis=0)
        top = tip.copy()
        if len(param) == 4:
            top = param[1:] + tip * param[0]
        # Specimen-specific stem. Tip from triangulation, taper and lean approximated.
        profile = np.array(
            [
                [0, 1],
                [0.021, 0.999],
                [0.024, 0.995],
                [0.026, 0.981],
                [0.026, 0.95],
                [0.025, 0.74],
                [0.024, 0.48],
                [0.024, 0.22],
                [0.025, 0.08],
                [0.027, 0.024],
            ]
        )
        assert len(profile) == stem_rows
        rings = []
        angle = np.arange(w) * 2 * np.pi / w
        for r, t in profile:
            xy = np.stack([np.cos(angle), np.sin(angle), np.zeros(w)], axis=1)
            rings.append(
                t * top
                + (1 - t) * center
                + r * xy
                + np.array([-0.014, 0.006, 0]) * (1 - t)
            )
        # Fade local lean into the dimple without crossing the first skin ring.
        pts = np.vstack((np.array(rings), points))
        pts[stem_rows - 1, :, :2] += [0.011, -0.005]
        pts[stem_rows - 2, :, :2] += [0.007, -0.003]
        pts[stem_rows - 3, :, :2] += [0.004, -0.002]
        pts[stem_rows - 1, :, 2] = points[0, :, 2] + 0.004
        pts[stem_rows - 2, :, 2] = points[0, :, 2] + 0.011
        pts[0] = top
        pts[-1] = points[-1].mean(axis=0)
    else:
        stem_rows = 0
        pts = Surface().sample(*grid(w, h + 1), param).reshape(h + 1, w, 3)
    # Parametric grid with a common geometry index for UV seam and each pole.
    vertices = np.vstack((pts[0, 0], pts[1:-1].reshape(-1, 3), pts[-1, 0]))
    index = np.arange((h - 1) * w).reshape(h - 1, w) + 1
    index = np.vstack((np.zeros(w, int), index, np.full(w, len(vertices) - 1)))
    index = np.c_[index, index[:, 0]]
    u, v = np.meshgrid(np.linspace(0, 1, w + 1), np.linspace(0, 1, h + 1))
    uv = np.c_[u.ravel(), v.ravel()]
    a = np.arange(index.size).reshape(index.shape)[:-1, :-1]
    tri = np.vstack(
        (
            np.stack((a, a + w + 1, a + w + 2), axis=-1)[:-1].reshape(-1, 3),
            np.stack((a, a + w + 2, a + 1), axis=-1)[1:].reshape(-1, 3),
        )
    )
    faces = index.ravel()[tri]
    m = trimesh.Trimesh(vertices, faces, process=False)
    if not (m.is_volume and m.euler_number == 2 and np.all(m.area_faces > 1e-14)):
        raise ValueError("Invalid geometry or winding")
    return m, index.ravel(), tri, uv, stem_rows / h


@njit(cache=True)
def raster(
    projected,
    faces,
    uv_tri,
    uv,
    height,
    width,
    with_uv,
    orthographic=False,
    cutout=None,
):
    """Pixel center at (x+.5, y+.5). Interpolate with the camera's projection."""
    depth = np.full((height, width), 1e5, np.float32)
    uvmap = np.zeros((height, width, uv.shape[1]), np.float32)
    for i in range(len(faces)):
        a, b, c = faces[i]
        x, y, d = projected[a]
        bx, by, bd = projected[b]
        cx, cy, cd = projected[c]
        xmin = max(0, int(np.floor(min(x, bx, cx))))
        xmax = min(width - 1, int(np.ceil(max(x, bx, cx))))
        ymin = max(0, int(np.floor(min(y, by, cy))))
        ymax = min(height - 1, int(np.ceil(max(y, by, cy))))
        ux, uy, vx, vy = bx - x, by - y, cx - x, cy - y
        det = ux * vy - uy * vx
        if abs(det) < 1e-12:
            continue
        for j in range(ymin, ymax + 1):
            for k in range(xmin, xmax + 1):
                dx, dy = k + 0.5 - x, j + 0.5 - y
                f = (dx * vy - dy * vx) / det
                g = (dy * ux - dx * uy) / det
                if f < -1e-7 or g < -1e-7 or f + g > 1.0000001:
                    continue
                if orthographic:
                    wa, wb, wc = 1 - f - g, f, g
                    z = wa * d + wb * bd + wc * cd
                    factor = 1.0
                else:
                    wa, wb, wc = (1 - f - g) / d, f / bd, g / cd
                    z = 1 / (wa + wb + wc)
                    factor = z
                if z >= depth[j, k]:
                    continue
                if cutout is not None:
                    # Reject open texels before writing depth, so that a
                    # second layer of fabric remains visible through a hole.
                    ia, ib, ic = uv_tri[i]
                    u = factor * (wa * uv[ia, 0] + wb * uv[ib, 0] + wc * uv[ic, 0])
                    v = factor * (wa * uv[ia, 1] + wb * uv[ib, 1] + wc * uv[ic, 1])
                    th, tw = cutout.shape
                    if not cutout[
                        min(th - 1, max(0, int(v * th))),
                        min(tw - 1, max(0, int(u * tw))),
                    ]:
                        continue
                depth[j, k] = z
                if with_uv:
                    for l in range(uv.shape[1]):
                        uvmap[j, k, l] = factor * (
                            wa * uv[uv_tri[i, 0], l]
                            + wb * uv[uv_tri[i, 1], l]
                            + wc * uv[uv_tri[i, 2], l]
                        )
    return depth, uvmap


def project_mesh(data, camera, h, w, with_uv=False, cutout=None):
    m, _, tri, uv, _ = data
    q = (m.vertices - camera.C) @ camera.R.T @ camera.K.T
    q[:, :2] /= q[:, 2:]
    return raster(
        np.asarray(q), np.asarray(m.faces), tri, uv, h, w, with_uv, False, cutout
    )


def sample_tex(tex, uv):
    h, w = tex.shape[:2]
    xy = uv * np.array([w, h], np.float32) - 0.5
    xy[:, :, 1] = xy[:, :, 1].clip(0, h - 1)
    return cv2.remap(tex, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def load_fit(params, key, tip, cfg):
    if cfg.get("geometry") not in ("hull", "guided", "outline"):
        return mesh(params[key], tip, stem=cfg["stem"])
    v, index, tri, uv = [
        params[key + "_" + name] for name in ("vertices", "index", "tri", "uv")
    ]
    body = trimesh.Trimesh(v, index[tri], process=False)
    if "cord" in params:
        body.vertex_attributes["cord"] = params["cord"]
    if "part_id" in params:
        body.vertex_attributes["part_id"] = params["part_id"]
    return body, index, tri, uv, None


def chart_grid(data, height, width):
    # A packed atlas has multiple islands with arbitrary geometry indices.
    m, _, tri, uv, _ = data
    xy = np.c_[uv * [width, height], np.ones(len(uv))]
    values = np.column_stack((m.vertices, m.vertex_normals))
    parts = []
    for channel in (0, 2, 4):
        depth, vals = raster(
            xy,
            tri,
            m.faces,
            np.ascontiguousarray(values[:, channel : channel + 2]),
            height,
            width,
            True,
        )
        parts.append(vals)
    grid = np.concatenate(parts, axis=-1)
    return grid[:, :, :3].copy(), unit(grid[:, :, 3:]), depth < 1e4


def eval_grid(data, height, width):
    """Sample the mesh UV chart, retaining continuity at the longitude seam."""
    if data[-1] is None:
        from scipy.ndimage import distance_transform_edt

        p, n, valid = chart_grid(data, height, width)
        fill = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        return p[tuple(fill)], n[tuple(fill)]
    m, index, _tri, uv, _ = data
    rows = int(np.count_nonzero(uv[:, 0] == 0))
    p = m.vertices[index].reshape(rows, -1, 3)
    n = m.vertex_normals[index].reshape(rows, -1, 3)

    def interp(x):
        a = np.arange(height, dtype=np.float32)
        b = np.arange(width, dtype=np.float32)
        xx, yy = np.meshgrid(
            (b + 0.5) * (x.shape[1] - 1) / width, (a + 0.5) * (rows - 1) / height
        )
        return cv2.remap(
            np.asarray(x, dtype=np.float32), xx, yy, cv2.INTER_LINEAR, borderMode=1
        )

    return interp(p), unit(interp(n))
