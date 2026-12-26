"""用 SimSure 零位的碰撞、分部质量和对齐矩阵构建锁定关节的刚体。"""

import json
import struct

import mujoco as mj
import numpy as np
import trimesh as tm


def source_glb(path, transform=None):
    # Keep original textures, materials, credits and local node transforms.
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + size])
    if transform is None:
        return doc["asset"]["extras"]
    nodes = doc["nodes"]
    scene = doc["scenes"][doc.get("scene", 0)]
    nodes.append(
        {
            "name": "registered",
            "matrix": transform.T.ravel().tolist(),
            "children": scene["nodes"],
        }
    )
    scene["nodes"] = [len(nodes) - 1]
    doc.pop("animations", None)
    encoded = json.dumps(doc, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    return (
        struct.pack(
            "<4sIII4s",
            b"glTF",
            2,
            len(raw) - size + len(encoded),
            len(encoded),
            b"JSON",
        )
        + encoded
        + raw[20 + size :]
    )


def assemble(folder, flip=False):
    frame = json.loads((folder / "visual.json").read_text())
    asset = json.loads((folder / "asset.json").read_text())
    model = mj.MjModel.from_xml_path(str(folder / "sim/fixed_main/model.xml"))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    maps = []
    for link in frame["links"].values():
        body = data.body(link["body"])
        T = tm.transformations.translation_matrix(body.xpos)
        T[:3, :3] = body.xmat.reshape(3, 3)
        maps.append(T @ np.array(link["T_body_from_source"]))
    if np.max(np.ptp(maps, axis=0)) > 2e-6:
        raise ValueError("原始可视网格未在统一零位")
    scene = tm.load(folder / "source.glb", force="scene", process=False)
    scene.apply_transform(maps[0])
    offset = scene.bounds.mean(axis=0)
    if not np.allclose(
        sorted(scene.extents), sorted(asset["frame"]["extent_m"]), atol=0.0031
    ):
        raise ValueError("几何尺寸与清单差异超出 3.1 mm")
    scene.apply_translation(-offset)
    visual = scene.to_geometry()
    parts = []
    for i in range(model.ngeom):
        if model.geom_type[i] != mj.mjtGeom.mjGEOM_MESH or not model.geom_contype[i]:
            raise ValueError("需要检查非网格或非碰撞部分")
        k = model.geom_dataid[i]
        start = model.mesh_vertadr[k]
        mesh = model.mesh_vert[start : start + model.mesh_vertnum[k]]
        pts = mesh @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i] - offset
        parts.append(tm.convex.convex_hull(pts))
    # Union only for the effective density. Contacts retain every source convex part.
    import manifold3d as mf

    union = mf.Manifold.batch_boolean(
        [mf.Manifold.hull_points(np.array(p.vertices)) for p in parts], mf.OpType.Add
    )
    if union.status() != mf.Error.NoError or union.volume() <= 0:
        raise ValueError("碰撞体并集计算失败")
    mass = float(model.body_mass.sum())
    if abs(mass - asset["total_mass_kg"]) > 1e-5:
        raise ValueError("分部质量不符")
    inertia = np.zeros((3, 3))
    for mi, R, diag, pos in zip(
        model.body_mass, data.ximat, model.body_inertia, data.xipos
    ):
        r = pos - data.subtree_com[0]
        R = R.reshape(3, 3)
        inertia += R @ np.diag(diag) @ R.T + mi * ((r @ r) * np.eye(3) - np.outer(r, r))
    com = data.subtree_com[0] - offset
    D = tm.transformations.translation_matrix(-offset)
    T = D @ maps[0]
    grips = json.loads((folder / "grasps.json").read_text())
    base = data.body("base")
    B = tm.transformations.translation_matrix(base.xpos - offset)
    B[:3, :3] = base.xmat.reshape(3, 3)
    # The tape measure is upside down at qpos0 (hook points upward).
    # Rotate the entire assembly including the grasp frame, not only the display.
    if flip:
        fix = np.diag([1.0, -1.0, -1.0, 1.0])
        visual.apply_transform(fix)
        for part in parts:
            part.apply_transform(fix)
        Q = fix[:3, :3]
        com = Q @ com
        inertia = Q @ inertia @ Q.T
        T = fix @ T
        B = fix @ B
    sites = [
        {
            "width_mm": round(g["width_m"] * 1000, 2),
            "pose": (B @ np.array(g["T"])).tolist(),
        }
        for g in grips["grasps"]
        if g["part"] == "whole object"
    ]
    extra = {
        "source_mu": np.unique(model.geom_friction[:, 0]).tolist(),
        "source_gripper": grips["test"]["gripper"],
        "source_grasps": sites,
        "source_transform": T.tolist(),
        "credit": source_glb(folder / "source.glb"),
        "volume_method": "convex_union",
        "mass_method": "SimSure qpos0",
        "inertia_method": "SimSure links + parallel axis",
        "zero_pose": True,
        "rotate_x_deg": 180 if flip else 0,
    }
    return visual, parts, mass, union.volume(), com, inertia, extra
