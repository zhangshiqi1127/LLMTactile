"""读取原始纹理和仿真表面，统一到米、Z 向上、包围盒中心。"""

import io

import numpy as np
import trimesh as tm
from PIL import Image

from scripts.prepare_squash_reconstruction_v1 import glb_parts, view


def load_pair(folder, source):
    if source == "YCB":
        raw = tm.load(
            folder / "textured.obj", force="mesh", process=False, maintain_order=False
        )
        tex = Image.open(folder / "texture_map.png").convert("RGB")
        uv = raw.visual.uv
        solid = tm.Trimesh(raw.vertices.copy(), raw.faces.copy(), process=False)
        solid.merge_vertices()
        v, f = raw.vertices.copy(), raw.faces.copy()
    else:
        import DracoPy

        doc, b = glb_parts(folder / "preview.glb")
        prim = doc["meshes"][0]["primitives"][0]
        dec = DracoPy.decode(
            view(doc, b, prim["extensions"]["KHR_draco_mesh_compression"]["bufferView"])
        )
        src = doc["textures"][
            doc["materials"][prim["material"]]["pbrMetallicRoughness"][
                "baseColorTexture"
            ]["index"]
        ]
        index = src.get(
            "source",
            src.get("extensions", {}).get("EXT_texture_webp", {}).get("source"),
        )
        tex = Image.open(
            io.BytesIO(view(doc, b, doc["images"][index]["bufferView"]))
        ).convert("RGB")
        v, f = dec.points.copy(), dec.faces.copy()
        uv = np.array(dec.tex_coord)
        # GLB texture origin is top-left, trimesh uses bottom-left.
        uv[:, 1] = 1 - uv[:, 1]
        solid = tm.load(folder / "mesh.obj", force="mesh")
    tex.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    visual = tm.Trimesh(
        v, f, process=False, visual=tm.visual.TextureVisuals(uv=uv, image=tex)
    )
    return visual, solid, tex


def transform(visual, solid):
    matrix, _ = tm.bounds.oriented_bounds(solid, angle_digits=2)
    # Put the broad face down, longest extent along X.
    matrix[:3, :] = matrix[[2, 1, 0], :]
    matrix[1, :] *= -1
    solid.apply_transform(matrix)
    visual.apply_transform(matrix)
    return matrix


def studio_render(visual, tex, az, el, side=384):
    from evaluate import studio

    m = visual.copy()
    m.vertices /= np.linalg.norm(m.vertices, axis=1).max()
    uv = m.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    return Image.fromarray(
        studio(
            (m, None, m.faces, uv, None), np.asarray(tex.convert("RGB")), az, el, side
        )
    )


def clean_seam(visual, solid):
    """仅去掉退化面、重复面，以及跨在已封闭边上的单三角毛刺。"""
    assert len(visual.faces) == len(solid.faces)
    keep = solid.nondegenerate_faces() & solid.unique_faces()
    edges, count = np.unique(
        np.sort(solid.faces[keep][:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2),
        axis=0,
        return_counts=True,
    )
    tips = np.unique(edges[count == 1])
    if (
        len(tips) == 3
        and (count == 3).sum() == 1
        and np.isin(edges[count == 3], tips).all()
    ):
        keep &= ~np.isin(solid.faces, tips).all(axis=1)
    if not keep.all():
        for m in (solid, visual):
            m.update_faces(keep)
            m.remove_unreferenced_vertices()
    return int((~keep).sum())


def weld_shell(mesh, distance_mm):
    """只修复指定扫描件的力学表面，限制合并距离及体积误差。"""
    import pymeshlab as ml

    if not 0 < distance_mm <= 0.5:
        raise ValueError("扫描表面合并距离超限")
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(mesh.vertices, mesh.faces))
    ms.meshing_merge_close_vertices(threshold=ml.PureValue(distance_mm / 1000))
    ms.meshing_remove_null_faces()
    ms.meshing_remove_unreferenced_vertices()
    result = ms.current_mesh()
    out = tm.Trimesh(result.vertex_matrix(), result.face_matrix(), process=False)
    # 孔道闭合后，两侧重叠的面须成对消去，只保留其中一面会留下非流形边。
    _, group, count = np.unique(
        np.sort(out.faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    out.update_faces(count[group] == 1)
    out.remove_unreferenced_vertices()
    if (
        not out.is_volume or out.body_count != 1 or out.euler_number != 2
        or abs(out.volume / mesh.volume - 1) > 0.001
        or np.max(np.abs(out.bounds - mesh.bounds)) > distance_mm / 1000
    ):
        raise ValueError("修复后的力学表面未通过拓扑、体积或尺寸检查")
    return out


def tetrahedra(m):
    import tetgen

    points, cells, *_ = tetgen.TetGen(
        np.array(m.vertices), np.asarray(m.faces, np.int32)
    ).tetrahedralize(switches="pq1.5/5a0.00000005Q")
    points, cells = np.array(points), np.array(cells)
    volumes = np.linalg.det(points[cells[:, 1:]] - points[cells[:, 0, None]]) / 6
    if not (
        np.isfinite(volumes).all()
        and volumes.min() > 0
        and abs(volumes.sum() / m.volume - 1) < 1e-4
    ):
        raise ValueError("四面体方向或积分体积错误")
    return points, cells, volumes


def decompose(m, max_parts):
    import coacd

    if max_parts == 1:
        return [m.convex_hull]
    coacd.set_log_level("error")
    # Work in the normalised scale of CoACD. Do not voxel-fill openings.
    parts = coacd.run_coacd(
        coacd.Mesh(np.array(m.vertices), np.array(m.faces, np.int32)),
        threshold=0.024,
        max_convex_hull=max_parts,
        preprocess_mode="off",
        resolution=2500,
        mcts_nodes=14,
        mcts_iterations=90,
        mcts_max_depth=3,
        decimate=True,
        max_ch_vertex=96,
        seed=42,
    )
    out = [tm.convex.convex_hull(p) for p, _ in parts]
    if not out or not all(h.is_volume and h.is_convex for h in out):
        raise ValueError("碰撞分解失败")
    return out
