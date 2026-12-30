"""G 仅使用一只原训练碗和一只独立的补充圆碗。"""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tarfile
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull
from risk_mvp import scene
from risk_mvp.frontend import hundred_e_jobs as W, censor_k as K
from risk_mvp.frontend.hundred_e_jobs import J, D

ROOT = Path("outputs/risk_mvp/hundred_G")
META = Path("dataset_release/hundred_G/porcelain.json")
PLASTIC = "ds_ext_008_plastic_bowl"
CHINA = "g_porcelain_coupe"
IDS = (PLASTIC, CHINA)
NAMES = {PLASTIC: "塑料碗", CHINA: "白瓷圆碗"}
MESH = "visual_geometry.obj"
_original_inputs = W.inputs
_original_mesh_path = D.mesh_path


def restore():
    spec = K.read(META)
    archive = META.with_suffix(".tar.gz")
    if spec["id"] != CHINA or K.digest(archive) != spec["sha256"]:
        raise ValueError("白瓷碗资产包不匹配")
    dest = ROOT / "assets" / CHINA
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as package:
        for name in (MESH, "visual_geometry.mtl", "texture.png"):
            path = dest / name
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                with package.extractfile(name) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                tmp.replace(path)
            if K.digest(path) != spec["files"][name]:
                raise ValueError(f"{name} 与原始资产不符")


def inputs(oid):
    if oid == PLASTIC:
        return _original_inputs(oid)
    if oid != CHINA:
        raise ValueError("G 只允许两件训练物体")
    spec = K.read(META)
    path = ROOT / "assets" / oid / MESH
    if K.digest(path) != spec["files"][MESH]:
        raise ValueError("白瓷碗网格变化")
    item = dict(
        mass_kg=spec["volume_m3"] * spec["density_kg_m3"],
        mu=spec["mu"],
        damage_N=D.catalog()["ph_mug"]["damage_N"],
    )
    return {oid: item}, path


def cavity_depth(parts, center):
    """沿物体中心竖线求各凸分块交段。只做建场时的几何检查，不向策略传递。"""
    top = -np.inf
    floor = -np.inf
    for vertices in parts:
        local = np.asarray(vertices, float) - center
        top = max(top, local[:, 2].max())
        eq = ConvexHull(local).equations
        z, b = eq[:, 2], eq[:, 3]
        if np.any((abs(z) < 1e-9) & (b > 1e-7)):
            continue
        hi = (-b[z > 1e-9] / z[z > 1e-9]).min()
        lo = (-b[z < -1e-9] / z[z < -1e-9]).max()
        if lo <= hi + 1e-7:
            floor = max(floor, hi)
    if not np.isfinite(floor):
        raise ValueError("中心竖线未找到碗底")
    return float(top - floor)


@contextmanager
def scene_for(oid, folder):
    items, path = inputs(oid)
    check = J.T.check_scene

    def mesh_path(root, name):
        return path if name == CHINA else _original_mesh_path(root, name)

    def inspect(sc, mu):
        check(sc, mu)
        geoms = sc.obj.base_link.geoms
        if not all(g.is_convex for g in geoms):
            raise ValueError("非凸碰撞分块不能用凸包核对")
        parts = [scene.cpu(g.get_verts()).reshape(sc.E, -1, 3)[0] for g in geoms]
        depth = cavity_depth(parts, sc.center0)
        J.save(folder / "geometry.json", dict(parts=len(parts), depth_mm=round(depth * 1000, 2)))
        if depth <= 0.25 * sc.info["extent_m"][2]:
            raise ValueError("实际碰撞体没有可确认的敞口内腔")

    with patch.object(W, "inputs", inputs), patch.object(D, "mesh_path", mesh_path), patch.object(
        J.T, "check_scene", inspect
    ):
        if oid == PLASTIC:
            yield
            return
        import genesis as gs

        original = gs.morphs.Mesh.__init__

        def open_mesh(self, *a, **kw):
            if str(kw.get("file")) == str(path):
                kw.update(decompose_object_error_threshold=0.0, decimate=False)
            original(self, *a, **kw)

        with patch.object(gs.morphs.Mesh, "__init__", open_mesh):
            yield
