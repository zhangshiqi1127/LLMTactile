"""生成 15 件增量与 100 件合并目录。"""

import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.extend(
    [str(root), str(root / "scripts/phone_mesh"), str(root / "outputs/phone_mesh/deps")]
)
for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
import hashlib
import tempfile
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np
import trimesh as tm
from catalog import HERE, INDEX, SELECT, parameters, read, save
from fetch import prepare
from geometry import (
    clean_seam,
    decompose,
    load_pair,
    studio_render,
    tetrahedra,
    transform,
    weld_shell,
)
from scipy.spatial.transform import Rotation
from simsure import assemble, source_glb

from dataset_release import damage_priors
from scripts.phone_mesh.export import geometry_check
from scripts.phone_physics.assets import simulator


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nums(x):
    return " ".join(f"{v:.12g}" for v in np.ravel(x))


def mjcf(dst, parts, mu, mass, com, I):
    # Keep the original mass and full (non-diagonal) inertia. Mesh contacts are convex.
    lines = [
        '<mujoco model="grasp_asset">',
        '<compiler inertiafromgeom="false"/>',
        "<asset>",
    ]
    lines.extend(
        f'<mesh name="p{i}" vertex="{nums(p.vertices)}"/>' for i, p in enumerate(parts)
    )
    lines += [
        '<mesh name="appearance" file="visual.obj" inertia="shell"/>',
        '<texture type="2d" name="tex" file="color.png"/>',
        '<material name="skin" texture="tex"/>',
        "</asset>",
        '<worldbody><body name="object"><freejoint/>',
        f'<inertial mass="{mass:.12g}" pos="{nums(com)}" fullinertia="{nums(I[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])}"/>',
        '<geom type="mesh" mesh="appearance" material="skin" contype="0" conaffinity="0" group="2"/>',
    ]
    lines.extend(
        f'<geom type="mesh" mesh="p{i}" group="3" rgba="0 0 0 0" friction="{mu} 0.005 0.0001"/>'
        for i in range(len(parts))
    )
    lines.append("</body></worldbody></mujoco>")
    path = dst / "rigid.xml"
    path.write_text("\n".join(lines))
    a = mj.MjModel.from_xml_path(str(path))
    if (
        a.ngeom != len(parts) + 1
        or not np.isclose(a.body_mass[1], mass)
        or not np.allclose(a.geom_friction[1:, 0], mu)
        or not np.allclose(a.body_ipos[1], com)
    ):
        raise ValueError("MJCF 参数回读失败")
    R = Rotation.from_quat(np.roll(a.body_iquat[1], -1)).as_matrix()
    if np.max(np.abs(R @ np.diag(a.body_inertia[1]) @ R.T - I)) > 1e-4 * np.linalg.norm(
        I
    ):
        raise ValueError("惯量回读失败")


def width_check(s, mass, sites):
    size = s.extents * 1000
    if min(size) < 35 or max(size) > 151 or not 0.025 <= mass <= 0.35:
        raise ValueError(f"外形或质量超出筛选范围 {size} {mass}")
    if sites:
        widths = [q["width_mm"] for q in sites]
        method = "source_whole_object_grip"
    else:
        # Central body, three parallel sections at 40%, 50%, 60% height.
        widths = []
        for frac in [0.4, 0.5, 0.6]:
            points = tm.intersections.mesh_plane(
                s, [0, 0, 1], [0, 0, s.bounds[0, 2] + frac * s.extents[2]]
            ).reshape(-1, 3)
            widths.append(round(float(np.ptp(points[:, 1]) * 1e3), 2))
        method = "Y_span_at_40_50_60_pct_Z"
    usable = [round(w, 2) for w in widths if 38 <= w <= 82]
    if len(usable) < 2:
        raise ValueError(f"抓取宽度不合适 {widths}")
    return {
        "method": method,
        "widths_mm": widths,
        "eligible_mm": usable,
        "representative_mm": round(float(np.median(usable)), 2),
        "xhand_tested": False,
    }


def write_visual(key, dst, folder, v, tex, T):
    # Z-up OBJ and y-up GLB. Preserve the original multi-material GLB where available.
    rot = tm.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    tex = tex.convert("RGB")
    tex.save(dst / "color.png")
    text = tm.exchange.obj.export_obj(
        v, include_texture=True, include_normals=True, write_texture=False, digits=9
    )
    lines = [l for l in text.splitlines() if not l.startswith(("mtllib ", "usemtl "))]
    (dst / "visual.obj").write_text(
        "mtllib visual.mtl\nusemtl skin\n" + "\n".join(lines) + "\n"
    )
    (dst / "visual.mtl").write_text("newmtl skin\nKd 1 1 1\nmap_Kd color.png\n")
    glb = dst / "visual.glb"
    if key.startswith("ss_"):
        glb.write_bytes(source_glb(folder / "source.glb", rot @ T))
    else:
        b = v.copy()
        b.visual = tm.visual.TextureVisuals(
            uv=v.visual.uv.copy(),
            material=tm.visual.material.PBRMaterial(
                baseColorTexture=tex, metallicFactor=0, roughnessFactor=0.58
            ),
        )
        b.apply_transform(rot)
        _ = b.vertex_normals
        b.export(glb, include_normals=True)
    scene = tm.load(glb, force="scene", process=False)
    scene.apply_transform(rot.T)
    if not np.allclose(scene.bounds, v.bounds, atol=0.0001) or not all(
        a.visual.kind == "texture" for a in scene.geometry.values()
    ):
        raise ValueError("GLB 几何或材质不匹配")
    obj = tm.load(dst / "visual.obj", force="mesh", process=False)
    if (
        not np.allclose(obj.bounds, v.bounds, atol=1e-6)
        or obj.visual.uv is None
        or obj.visual.material.image is None
    ):
        raise ValueError("OBJ 贴图不匹配")
    az = SELECT[key][3]
    for j, (a, e) in enumerate([(az, 22), (az + 95, 25), (az + 180, 12), (az + 5, 71)]):
        studio_render(v, tex, a, e, 660).resize((440, 440)).save(
            dst / f"view{j}.webp", quality=88
        )


def build(key, dst, raw):
    _, name, feature, _ = SELECT[key]
    info = read(INDEX)[key]
    folder = raw / key
    dst.mkdir(exist_ok=True, parents=True)
    quality = {}
    if key.startswith("ss_"):
        v, parts, mass, volume, com, I, extra = assemble(
            folder, flip=key == "ss_tape_measure"
        )
        T = np.array(extra["source_transform"])
        tex = v.visual.material.baseColorTexture
        solid = tm.util.concatenate(parts)
        values, evidence = parameters(key, volume, mass)
        extra.update(evidence)
        quality["collision"] = "source_compound"
    else:
        v, solid, tex = load_pair(folder, info["dataset"])
        if key.startswith("ycb_"):
            quality["removed_faces"] = clean_seam(v, solid)
        T = transform(v, solid)
        # 选定放置姿态后再截取夹宽。外观、碰撞、惯量与四面体共用同一坐标系。
        if "roll_deg" in info:
            roll = tm.transformations.rotation_matrix(
                np.deg2rad(info["roll_deg"]), [1, 0, 0]
            )
            v.apply_transform(roll)
            solid.apply_transform(roll)
            T = roll @ T
        if "weld_mm" in info:
            scan = solid
            solid = weld_shell(scan, info["weld_mm"])
            quality.update(
                weld_mm=info["weld_mm"],
                relative_volume_change=float(solid.volume / scan.volume - 1),
            )
        quality.update(geometry_check(solid, True))
        volume = float(solid.volume)
        values, extra = parameters(key, volume)
        mass = values["mass_kg"]
        com = solid.center_mass
        I = solid.moment_inertia * mass / volume
        extra.update(
            source_transform=T.tolist(),
            volume_method="closed_surface",
            inertia_method="uniform_volume",
        )
        n = 12 if solid.volume / solid.convex_hull.volume < 0.90 else 1
        parts = decompose(solid, n)
        quality["collision"] = "CoACD" if n > 1 else "convex_hull"
        if values["model"] == "fem":
            pts, cells, _ = tetrahedra(solid)
            np.savez_compressed(dst / "fem.npz", vertices_m=pts, tetrahedra=cells)
            with np.load(dst / "fem.npz") as a:
                pts, cells = a["vertices_m"], a["tetrahedra"]
                d = np.linalg.det(pts[cells[:, 1:]] - pts[cells[:, 0, None]]) / 6
                if not (
                    np.isfinite(d).all()
                    and d.min() > 0
                    and abs(d.sum() / volume - 1) < 0.0001
                    and np.allclose(
                        [pts.min(0), pts.max(0)], solid.bounds, atol=0.00001
                    )
                ):
                    raise ValueError("FEM 体积或坐标系错误")
                quality.update(
                    tetrahedra=len(d),
                    min_cell_m3=float(d.min()),
                    tet_volume_error=abs(float(d.sum() / volume - 1)),
                )
    screen = width_check(solid, mass, extra.get("source_grasps"))
    delta = float(np.max(np.abs(v.bounds - solid.bounds)) * 1000)
    if (
        delta > 4
        or not all(x.is_volume and x.is_convex for x in parts)
        or np.min(np.linalg.eigvalsh(I)) <= 0
    ):
        raise ValueError(f"视觉和碰撞差异或刚体惯量异常 {delta}")
    quality.update(max_bound_diff_mm=delta, convex_parts=len(parts))
    write_visual(key, dst, folder, v, tex, T)
    solid.export(dst / "surface.obj", include_texture=False, digits=10)
    s = tm.load(dst / "surface.obj", force="mesh", process=False)
    if not np.allclose(s.bounds, solid.bounds, atol=1e-7):
        raise ValueError("碰撞网格回读失败")
    np.savez_compressed(dst / "hulls.npz", *[p.vertices for p in parts])
    mjcf(dst, parts, values["friction"], mass, com, I)
    settings = simulator(values, volume)
    settings["identification"] = dict(
        id=key,
        name=name,
        source=info["dataset"],
        source_id=info["id"],
        volume_m3=volume,
        center_of_mass_m=com.tolist(),
        inertia_at_com_kg_m2=I.tolist(),
        **extra,
    )
    damage_priors.assign(settings["identification"], damage_priors.load()[key])
    settings["geometry"] = {
        "surface": "surface.obj",
        "convex_parts": "hulls.npz",
        "visual_y_up": "visual.glb",
        "visual_z_up": "visual.obj",
        "tetrahedra": "fem.npz" if values["model"] == "fem" else None,
        "units": "m",
    }
    save(dst / "genesis.json", settings)
    result = dict(
        id=key,
        name=name,
        feature=feature,
        dataset=info["dataset"],
        source="simulation",
        model=values["model"],
        mass_g=mass * 1000,
        density_kg_m3=mass / volume,
        mu_used=values["friction"],
        mu_kind=extra["mu_kind"],
        E_Pa=values["E_Pa"],
        nu_assumed=values["nu"],
        damage_force_N=settings["identification"]["damage_force_N"],
        **damage_priors.columns(settings["identification"]),
        screen=screen,
        quality=quality,
        **dict(zip(["x_mm", "y_mm", "z_mm"], (v.extents * 1000).round(3).tolist())),
    )
    result["files"] = {
        p.name: sha(p)
        for p in sorted(dst.iterdir())
        if p.is_file() and p.name != "summary.json"
    }
    save(dst / "summary.json", result)
    print(key, screen["representative_mm"], quality["convex_parts"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--raw", type=Path, default=HERE / "raw")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--zip", action="store_true")
    ap.add_argument(
        "--new-only", action="store_true", help="单独恢复 15 件新增资产，无需本机旧快照"
    )
    args = ap.parse_args()
    if (
        args.jobs < 1
        or len(set(args.ids)) != len(args.ids)
        or (args.zip and (args.new_only or args.ids))
        or (args.index_only and args.ids)
    ):
        ap.error("检查并发量、重复 ID 和打包选项")
    ids = args.ids or list(SELECT)
    if not set(ids) <= set(SELECT):
        ap.error("无效物体名")
    if not args.index_only:
        prepare(ids, args.raw)
        target = HERE / "assets"
        target.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as temp:
            with ProcessPoolExecutor(args.jobs) as pool:
                jobs = [pool.submit(build, k, Path(temp) / k, args.raw) for k in ids]
                for j in jobs:
                    j.result()
            for k in ids:
                if (target / k).exists():
                    (target / k).rename(Path(temp) / ("old_" + k))
                (Path(temp) / k).rename(target / k)
    if args.new_only and not args.ids:
        from release import additions, sheet
        from viewer import credits, generate

        fresh = additions()
        credits()
        generate(fresh)
        sheet(fresh)
    elif not args.ids or args.index_only:
        from release import publish

        publish(args.zip)


if __name__ == "__main__":
    main()
