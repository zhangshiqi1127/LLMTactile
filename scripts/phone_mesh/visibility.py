"""Soft self-shadow and open textile detail independent of the training views."""

import numpy as np
from mesh import raster


def sky_visibility(data, valid, count=48):
    """Cosine-weighted visibility of the sky at vertices, interpolated on UV islands."""
    mesh, _, tri, uv, _ = data
    xyz = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    seen = np.zeros(len(xyz))
    total = np.zeros(len(xyz))
    side = 640
    scale = (side - 6) / (2 * np.linalg.norm(xyz, axis=1).max())
    for j in range(count):
        z = (2 * j + 1) / count - 1
        theta = j * np.pi * (3 - np.sqrt(5))
        right = np.array([np.sin(theta), -np.cos(theta), 0.0])
        ray = np.array(
            [np.cos(theta) * np.sqrt(1 - z * z), np.sin(theta) * np.sqrt(1 - z * z), z]
        )
        screen = (
            xyz @ np.stack([right, np.cross(right, ray), -ray]).T * scale + side / 2
        )
        depth, _ = raster(screen, mesh.faces, tri, uv, side, side, False, True)
        x, y = screen[:, :2].astype(int).T
        cosine = np.maximum(normals @ ray, 0)
        # Slope bias avoids self-shadowing of foreshortened triangles.
        seen += cosine * (depth[y, x] + 0.85 / cosine.clip(0.18) > screen[:, 2])
        total += cosine
    weights = seen / total.clip(1e-7)
    # Smooth quantization without bridging a fold or a slot across open air.
    edges = mesh.edges_unique
    for _ in range(2):
        a, b = edges.T
        adj = np.bincount(a, weights[b], minlength=len(xyz)) + np.bincount(
            b, weights[a], minlength=len(xyz)
        )
        weights = 0.45 * weights + 0.55 * adj / mesh.vertex_degree.clip(1)
    h, w = valid.shape
    _, im = raster(
        np.c_[uv * [w, h], np.ones(len(uv))],
        tri,
        mesh.faces,
        np.c_[weights, weights],
        h,
        w,
        True,
    )
    return im[valid, 0].clip(0, 1)


def weave(p, n, settings):
    """Twin bias threads, on the dominant tangent plane. Pitch uses fit coordinates."""
    pitch = settings["pitch"]
    ratio = settings["thread_fraction"]
    if not 0.001 < pitch < 1 or not 0.05 < ratio < 0.95:
        raise ValueError("请检查织物网格的间距和纱线占比")
    axis = np.argmax(abs(n), axis=1)
    i = np.arange(len(axis))
    a = p[i, (axis + 1) % 3] / pitch
    b = p[i, (axis + 2) % 3] / pitch
    s = (a + b) * 0.7071 + 0.33 * np.sin(b * 0.42)
    t = (a - b) * 0.7071 + 0.29 * np.sin(a * 0.53)
    dist = np.minimum(abs(s - np.rint(s)), abs(t - np.rint(t)))
    return np.clip(0.5 + (0.5 * ratio - dist) * 9, 0, 1)
