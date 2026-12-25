"""由净质量和容器截面积求直立静置液位。坐标和密度分别用米、kg/m³。"""

import numpy as np
import trimesh


def below(mesh, z):
    """Close a horizontal cut by a signed triangle fan, for integration only."""
    cut = mesh.slice_plane([0, 0, z], [0, 0, -1])
    cut.merge_vertices(digits_vertex=10)
    edges = cut.edges[trimesh.grouping.group_rows(cut.edges_sorted, require_count=1)]
    if not len(edges):
        return cut
    if not np.allclose(cut.vertices[edges, 2], z, atol=1e-7):
        raise ValueError("液面以外有开口")
    faces = np.c_[edges[:, ::-1], np.full(len(edges), len(cut.vertices))]
    return trimesh.Trimesh(
        np.vstack((cut.vertices, [0, 0, z])),
        np.vstack((cut.faces, faces)),
        process=False,
    )


def liquid_level(mesh, mass_g, settings):
    from scipy.optimize import brentq

    net = mass_g - settings["tare_g"]
    density = settings.get("density_kg_m3", 1000)
    fraction = settings.get("interior_fraction", 1)
    if (
        net < 0
        or settings["tare_g"] <= 0
        or not 0 < fraction <= 1
        or density <= 0
        or not mesh.is_volume
    ):
        raise ValueError("液体质量、容积比例或外形无效")
    if net == 0:
        return None
    low, high = mesh.bounds[:, 2]
    target = net / 1000 / density / fraction

    def difference(u):
        if u <= -1:
            return -target
        return below(mesh, low + (high - low) * (u + 1) / 2).volume - target

    cap = settings["cap_from"]
    if not -1 < cap <= 1 or difference(cap) <= 0:
        raise ValueError("瓶肩下的可用容积不足，请核对称重和尺寸")
    return float(brentq(difference, -1, cap, xtol=1e-7))


def filled_inertia(mesh, mass_g, settings):
    """Uniform shell plus the upright fill. Return centre and central inertia in SI."""
    from numpy import eye, outer

    t = mesh.triangles
    w = mesh.area_faces / mesh.area
    c = w @ t.mean(axis=1)
    t = t - c
    s = t.sum(axis=1)
    cov = (np.einsum("f,fki,fkj->ij", w, t, t) + np.einsum("f,fi,fj->ij", w, s, s)) / 12
    parts = [(settings["tare_g"] / 1000, c, np.trace(cov) * eye(3) - cov)]
    level = settings["level"]
    net = mass_g - settings["tare_g"]
    if net < 0 or (level is None) != (net == 0):
        raise ValueError("液面与称重不一致")
    height_mm = None
    if level is not None:
        height = (1 + level) * mesh.extents[2] / 2
        liquid = below(mesh, mesh.bounds[0, 2] + height)
        predicted = (
            liquid.volume
            * settings.get("interior_fraction", 1)
            * settings.get("density_kg_m3", 1000)
        )
        if not liquid.is_volume or not np.isclose(predicted, net / 1000, rtol=1e-5):
            raise ValueError("液体体积与净质量不一致")
        height_mm = float(height * 1000)
        parts.append(
            (net / 1000, liquid.center_mass, liquid.moment_inertia / liquid.volume)
        )
    center = sum(m * p for m, p, _ in parts) / (mass_g / 1000)
    inertia = np.zeros((3, 3))
    for m, p, specific in parts:
        d = p - center
        inertia += m * (specific + (d @ d) * eye(3) - outer(d, d))
    return (
        center,
        inertia,
        {"net_mass_g": round(net, 6), "height_from_base_mm": height_mm, **settings},
    )


def split_inertia(mesh, mass_kg, axis, boundary, lower_density_kg_m3):
    """Use a known/assumed density on one side, solve the rest from the scale."""
    if axis not in ("x", "y", "z") or not -1 < boundary < 1 or lower_density_kg_m3 <= 0:
        raise ValueError("请检查分界轴、位置和密度")
    order = np.roll(np.arange(3), 2 - "xyz".index(axis))
    body = mesh.copy()
    body.vertices = body.vertices[:, order]
    cut = body.bounds[0, 2] + (1 + boundary) * body.extents[2] / 2
    lower = below(body, cut)
    m1 = lower_density_kg_m3 * lower.volume
    if not lower.is_volume or not 0 < m1 < mass_kg or not lower.volume < body.volume:
        raise ValueError("分区质量与总质量不相容")
    other = (mass_kg - m1) / (body.volume - lower.volume)
    # Integrals are additive. Start with the whole body, then correct the dense end.
    center = (
        body.center_mass * body.volume * other
        + lower.center_mass * lower.volume * (lower_density_kg_m3 - other)
    ) / mass_kg
    inertia = np.zeros((3, 3))
    for part, density in [(body, other), (lower, lower_density_kg_m3 - other)]:
        d = part.center_mass - center
        inertia += density * (
            part.moment_inertia + part.volume * ((d @ d) * np.eye(3) - np.outer(d, d))
        )
    inv = np.argsort(order)
    return center[inv], inertia[np.ix_(inv, inv)], float(other)
