"""Offline integration of the published physical geometries. No simulator stepping."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "mass_properties.json"

# Air-filled shells or empty packaging with no modeled cavity.
# Use the area distribution, not the mass of an imaginary solid fill.
SKIN = {"lightbulb", "new_21", "new_22", "phone_spray_bottle", "paper_cup"}
BALL = "056_tennis_ball"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def surface(mesh):
    """Centroid and specific central inertia of uniform triangular laminae."""
    t = mesh.triangles
    w = mesh.area_faces / mesh.area
    center = w @ t.mean(axis=1)
    t = t - center
    s = t.sum(axis=1)
    cov = (np.einsum("f,fki,fkj->ij", w, t, t) + np.einsum("f,fi,fj->ij", w, s, s)) / 12
    return center, np.trace(cov) * np.eye(3) - cov


def usd_parts(path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path.resolve()))
    if (
        UsdGeom.GetStageMetersPerUnit(stage) != 1
        or UsdGeom.GetStageUpAxis(stage) != "Z"
    ):
        raise ValueError(path)
    cache = UsdGeom.XformCache()
    parts = []
    for body in stage.GetDefaultPrim().GetChildren():
        mass = body.GetAttribute("physics:mass")
        if not mass or not mass.Get():
            continue
        meshes = []
        for prim in Usd.PrimRange(body):
            if not prim.IsA(UsdGeom.Mesh) or "/Collisions/" in str(prim.GetPath()):
                continue
            obj = UsdGeom.Mesh(prim)
            v = np.asarray(obj.GetPointsAttr().Get())
            mat = np.array(cache.GetLocalToWorldTransform(prim))
            v = (np.c_[v, np.ones(len(v))] @ mat)[:, :3]
            if np.any(np.asarray(obj.GetFaceVertexCountsAttr().Get()) != 3):
                raise ValueError(path)
            meshes.append(
                trimesh.Trimesh(
                    v,
                    np.asarray(obj.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
                    process=False,
                )
            )
        mesh = trimesh.util.concatenate(meshes)
        parts.append((mass.Get(), *surface(mesh), mesh))
    mass = sum(x[0] for x in parts)
    center = sum(m * c for m, c, _, _ in parts) / mass
    inertia = np.zeros((3, 3))
    for m, c, I, _ in parts:
        delta = c - center
        inertia += m * (I + np.eye(3) * (delta @ delta) - np.outer(delta, delta)) / mass
    hull = trimesh.util.concatenate([x[3] for x in parts]).convex_hull
    return center, inertia, hull.volume, mass


def mjcf(path, ident):
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(path.resolve()))
    if m.nbody != 2:
        raise ValueError(path)
    (gid,) = np.where(m.geom_contype > 0)[0]
    if ident == BALL:
        # Rod Cross, spin of a tennis ball, alpha=I/(mR²) for a hollow ball.
        r = float(m.geom_size[gid, 0])
        return (
            m.body_ipos[1],
            np.eye(3) * (0.55 * r * r),
            4 * np.pi * r**3 / 3,
            "hollow_ball",
            "envelope",
        )
    if m.geom_type[gid] != mj.mjtGeom.mjGEOM_BOX:
        raise ValueError(path)
    R = np.empty(9)
    mj.mju_quat2Mat(R, m.body_iquat[1])
    R = R.reshape(3, 3)
    I = R @ np.diag(m.body_inertia[1]) @ R.T / m.body_mass[1]
    return (
        m.body_ipos[1],
        I,
        8 * np.prod(m.geom_size[gid]),
        "collision_box",
        "collision_box",
    )


def integrate(o, snap):
    import numpy as np

    paths = o["asset_paths"]
    ident = o["id"]

    def resolve(rel):
        f = snap / rel
        return f if f.is_file() else ROOT / rel

    key = next(
        k
        for k in ("closed_surface_ply", "surface_obj", "visual_obj", "path")
        if paths.get(k)
    )
    path = resolve(paths[key])
    volume_kind = "closed_mesh"
    if ident in (BALL, "new_18", "new_19"):
        key = "path"
        path = resolve(paths[key])
        c, I, vol, model, volume_kind = mjcf(path, ident)
    elif ident == "new_12":
        c, I, vol, mass = usd_parts(path)
        if abs(mass * 1000 - o["parameters"]["mass_g"]["value"]) > 0.01:
            raise ValueError(path)
        model = "lid_tray_shells"
        volume_kind = "convex_envelope"
    else:
        mesh = trimesh.load(path, force="mesh")
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        if not mesh.is_volume:
            if ident != "new_14":
                raise ValueError(path)
            mesh = mesh.convex_hull
            volume_kind = "convex_envelope"
        vol = mesh.volume
        if ident in SKIN:
            model = "thin_surface"
            c, I = surface(mesh)
        else:
            model = "uniform_volume"
            c, I = mesh.center_mass, mesh.moment_inertia / mesh.volume
    if not vol > 0 or not np.isfinite(c).all() or not (np.linalg.eigvalsh(I) > 0).all():
        raise ValueError(ident)
    entry = {
        "input": paths[key],
        "sha256": sha(path),
        "volume_m3": float(vol),
        "volume_basis": volume_kind,
        "distribution": model,
        "com_m": c.tolist(),
        "inertia_per_kg_m2": I.tolist(),
    }
    t = o.get("tetrahedral_candidate_path")
    if t:
        tet = resolve(t)
        with np.load(tet, allow_pickle=False) as f:
            points = f["vertices_m"].astype(float)[f["tetrahedra"]]
        v = np.linalg.det(points[:, 1:] - points[:, :1]) / 6
        if not np.all(v > 0):
            raise ValueError((ident, v.min()))
        entry.update(tet_volume_m3=float(v.sum()), tet_input=t, tet_sha256=sha(tet))
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "manifest.json").read_text())
    previous = json.loads(OUT.read_text()) if args.check else None
    rows = {}
    for o in data["objects"]:
        ident = o["id"]
        row = integrate(o, ROOT / data["root_path"])
        if args.check:
            for k, v in row.items():
                if isinstance(v, str):
                    assert v == previous[ident][k], (ident, k)
                else:
                    np.testing.assert_allclose(
                        v, previous[ident][k], atol=1e-12, rtol=1e-6
                    )
        rows[ident] = row
    if not args.check:
        OUT.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    print(
        len(rows),
        "套几何积分，",
        sum("tet_input" in v for v in rows.values()),
        "套四面体",
    )


if __name__ == "__main__":
    main()
