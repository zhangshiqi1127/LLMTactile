"""Export seam-free indexed geometry and aligned UV imagery, in metres."""

import json
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform


def geometry_check(m, allow_handles=False, expected_handles=None):
    ms = pymeshlab.MeshSet()
    ms.add_mesh(
        pymeshlab.Mesh(
            vertex_matrix=np.array(m.vertices), face_matrix=np.array(m.faces)
        )
    )
    ms.compute_selection_by_self_intersections_per_face()
    hits = ms.current_mesh().selected_face_number()
    topology_ok = m.euler_number == 2 or (
        allow_handles and m.euler_number <= 0 and m.euler_number % 2 == 0
    )
    if expected_handles is not None:
        if type(expected_handles) is not int or expected_handles < 0:
            raise ValueError("通孔数应为非负整数")
        topology_ok = m.euler_number == 2 - 2 * expected_handles
    if not m.is_volume or m.body_count != 1 or not topology_ok or hits:
        raise ValueError(
            f"几何校验失败，封闭体={m.is_volume}，连通块={m.body_count}，欧拉示性数={m.euler_number}，自交面={hits}"
        )
    return {
        "watertight": bool(m.is_watertight),
        "winding_consistent": bool(m.is_winding_consistent),
        "euler": int(m.euler_number),
        "self_intersecting_faces": hits,
        "vertices": len(m.vertices),
        "triangles": len(m.faces),
    }


def save_asset(folder, data, texture, config, axis="height", glb_only=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    m, index, faces, uv, _ = data
    xy = m.vertices[:, :2]
    outline = xy[ConvexHull(xy).vertices]
    dist = squareform(pdist(outline))
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    width = float(dist[i, j])
    along = (outline[j] - outline[i]) / width
    depth = float(np.ptp(outline @ [-along[1], along[0]]))
    horizontal_span = width
    if config.get("axis_dimensions"):
        width, depth = map(float, m.extents[:2])
    dims = {"width_mm": width, "height_mm": float(m.extents[2]), "depth_mm": depth}
    if "measurements" in config:
        measured = config["measurements"]
        key = next((key for key in dims if measured.get(key) is not None), None)
        axis = key[:-3] if key else "unscaled"
        source = "object.json" if key else "placeholder width 100 mm, not measured"
        factor = 0.001 * (measured[key] / dims[key] if key else 100.0 / width)
    else:
        source = (
            config["height_source"]
            if axis == "height"
            else "upper end of approximate range"
        )
        factor = (
            config["height_mm"] / m.extents[2]
            if axis == "height"
            else config["alternative_width_mm"] / width
        ) * 0.001
    if factor <= 0:
        raise ValueError("Invalid scale")
    center = m.bounds.mean(axis=0)
    xyz = (m.vertices - center) * factor
    norm = m.vertex_normals
    uv = uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    tex = Image.fromarray(texture)
    style = config.get("appearance", {})
    alpha = style.get("opacity", 1.0)
    rough = style.get("roughness", 0.56)
    blend = {}
    mapped_alpha = texture.shape[2] == 4
    if alpha < 1 or mapped_alpha:
        blend = {
            "alphaMode": "BLEND",
            "baseColorFactor": [255, 255, 255, max(1, round(alpha * 255))],
        }
    masked = "weave" in style
    if masked:
        if not mapped_alpha or alpha != 1:
            raise ValueError("镂空网纱需要独立的透明通道")
        blend.update(alphaMode="MASK", alphaCutoff=0.46)
    relief = style.get("relief", 0)
    metal = style.get("metallic", 0.0)
    if relief:
        from finish import relief_map

        normals = relief_map(texture[:, :, :3], relief, style.get("patches", []))
        blend["normalTexture"] = Image.fromarray(normals)
    material = trimesh.visual.material.PBRMaterial(
        name="skin",
        baseColorTexture=tex,
        metallicFactor=metal,
        roughnessFactor=rough,
        **blend,
    )
    visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh = trimesh.Trimesh(
        vertices=xyz[index],
        vertex_normals=norm[index],
        faces=faces,
        visual=visual,
        process=False,
    )
    M = np.eye(4)
    M[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    mesh.apply_transform(M)
    name = config["asset_name"]
    glb = folder / f"{name}.glb"
    mesh.export(glb, include_normals=True)
    reloaded = trimesh.load(glb, force="mesh", process=False)
    if (
        not np.allclose(reloaded.extents, mesh.extents, atol=1e-7)
        or not np.allclose(reloaded.visual.uv, uv, atol=1e-6)
        or not np.array_equal(
            np.asarray(reloaded.visual.material.baseColorTexture), texture
        )
    ):
        raise ValueError("GLB round-trip failed")
    if relief and not np.array_equal(
        np.asarray(reloaded.visual.material.normalTexture), normals
    ):
        raise ValueError("GLB 法线贴图回读不一致")
    if alpha < 1 and (
        reloaded.visual.material.alphaMode != "BLEND"
        or abs(reloaded.visual.material.baseColorFactor[3] / 255.0 - alpha) > 1 / 255
    ):
        raise ValueError("GLB 透明度回读不一致")
    info = {
        "unit": "m",
        "origin": "bounding-box center",
        "glb_up": "+Y",
        "obj_ply_up": "+Z",
        "scale_from": axis,
        "scale_source": source,
        "xyz_mm": (m.extents * factor * 1000).tolist(),
        "max_horizontal_width_mm": horizontal_span * factor * 1000,
        "dimension_method": "axis-aligned, constrained"
        if config.get("axis_dimensions")
        else "horizontal diameter and perpendicular extent",
        "center_in_fit_coordinates": center.tolist(),
        "metres_per_fit_unit": factor,
        "texture_px": tex.size,
        "geometry": geometry_check(
            m, config.get("geometry") == "hull", config.get("expected_handles")
        ),
        "representation": config.get("geometry", "radial"),
        "glb_round_trip": True,
    }
    if alpha < 1 or "roughness" in style or relief or metal:
        info["material"] = {"opacity": alpha, "roughness": rough}
        if relief:
            info["material"]["normal_source"] = "albedo_detail_approximation"
        if metal:
            info["material"]["metallic"] = metal
    if mapped_alpha:
        info.setdefault("material", {"opacity": alpha, "roughness": rough})[
            "alpha_map"
        ] = True
        if "transparent_profile" in style:
            info["material"]["transparent_profile"] = style["transparent_profile"]
        if masked:
            info["material"]["alpha_cutoff"] = 0.46
        if reloaded.visual.material.alphaMode != blend["alphaMode"]:
            raise ValueError("GLB 透明贴图回读失败")
    if "axis_sources" in config:
        info["axis_sources"] = config["axis_sources"]
        info["scale_source"] = "object.json/" + config["axis_sources"][axis]
    if "expected_handles" in config:
        info["expected_handles"] = config["expected_handles"]
    if "measurements" in config:
        estimates = {k: v * factor * 1000 for k, v in dims.items()}
        info.update(
            dimensions=estimates,
            measurement_deltas_mm={
                key[:-3]: estimates[key] - measured[key]
                for key in dims
                if measured.get(key) is not None
            },
            mass_g=measured.get("mass_g"),
        )
    if not glb_only:
        tex.save(folder / "skin.png", compress_level=3)
        if relief:
            blend["normalTexture"].save(folder / "normal.png", compress_level=3)
        if mapped_alpha:
            tex.getchannel("A").save(folder / "opacity.png")
        (folder / f"{name}.mtl").write_text(
            "newmtl skin\nKd 1 1 1\nKs 0.04 0.04 0.04\nNs 40\nmap_Kd skin.png\n"
            + ("map_d opacity.png\n" if mapped_alpha else "")
            + ("norm normal.png\n" if relief else "")
            + (f"d {alpha:g}\n" if alpha < 1 else "")
        )
        with (folder / f"{name}.obj").open("w") as f:
            f.write(f"# metres, Z-up\nmtllib {name}.mtl\no {name}\n")
            np.savetxt(f, xyz, fmt="v %.10f %.10f %.10f")
            np.savetxt(f, uv, fmt="vt %.8f %.8f")
            np.savetxt(f, norm, fmt="vn %.8f %.8f %.8f")
            f.write("usemtl skin\ns 1\n")
            for a, b, c in faces + 1:
                f.write(
                    "f "
                    + " ".join(
                        f"{index[i - 1] + 1}/{i}/{index[i - 1] + 1}" for i in (a, b, c)
                    )
                    + "\n"
                )
        ply = folder / f"{name}_surface.ply"
        trimesh.Trimesh(xyz, m.faces, process=False).export(ply)
        check = trimesh.load(ply, process=False)
        if not check.is_volume or not np.allclose(check.extents, m.extents * factor):
            raise ValueError("PLY round-trip failed")
    (folder / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
