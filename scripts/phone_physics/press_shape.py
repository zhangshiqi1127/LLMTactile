"""Press-specific pose and an opt-in solid core for wrappers and thin protrusions."""

import numpy as np
from scipy.spatial.transform import Rotation


def core(mesh, radius_mm):
    """Smooth the occupancy over a sub-probe length. Keep the largest closed solid."""
    import igl
    import trimesh
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    pitch = max(mesh.extents) / 60
    sigma = radius_mm * 0.001 / pitch
    if not 0.5 <= sigma <= 4:
        raise ValueError("平滑长度超出代理网格分辨率")
    axes = [
        np.arange(a - 4 * sigma * pitch, b + (4 * sigma + 1) * pitch, pitch)
        for a, b in mesh.bounds.T
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    phi = igl.signed_distance(
        grid.reshape(-1, 3),
        mesh.vertices,
        mesh.faces,
        igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
    )[0]
    field = gaussian_filter((phi.reshape(grid.shape[:-1]) < 0).astype(float), sigma)
    v, f, *_ = marching_cubes(field, level=0.5, allow_degenerate=False)
    solid = trimesh.Trimesh(v * pitch + grid[0, 0, 0], f)
    solid.fix_normals(multibody=True)
    m = max(solid.split(only_watertight=False), key=lambda part: abs(part.volume))
    if (
        not m.is_volume
        or m.euler_number != 2
        or not 0.80 < m.volume / mesh.volume < 1.1
    ):
        raise ValueError("平滑导致体积或拓扑变化过大")
    return m


def prepare(mesh, setup):
    if not setup:
        return mesh
    m = mesh.copy()
    if "core_sigma_mm" in setup:
        m = core(m, float(setup["core_sigma_mm"]))
    m.apply_transform(transform(setup))
    return m


def transform(setup):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler(
        "xyz", setup.get("rotation_deg", [0.0, 0.0, 0.0]), degrees=True
    ).as_matrix()
    return matrix
