"""Non-destructive release calibration. Preserve capture annotations and previous fit statistics."""

import base64
import csv
import hashlib
import json
import struct

CAN = "Aluminum_beverage_can"
SOURCE = "https://www.crowncork.com/beverage-packaging/products/beverage-cans/113oz-330ml-standard"


def save(f, x):
    f.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def scale_glb(path, scale):
    """Change only positions and normals; keep the embedded texture bytes."""
    import numpy as np

    src = path.read_bytes()
    n = struct.unpack_from("<I", src, 12)[0]
    header = json.loads(src[20 : 20 + n])
    data = bytearray(src[28 + n :])
    (prim,) = header["meshes"][0]["primitives"]
    for field in ("POSITION", "NORMAL"):
        a = header["accessors"][prim["attributes"][field]]
        view = header["bufferViews"][a["bufferView"]]
        assert (
            a["componentType"] == 5126
            and a["type"] == "VEC3"
            and "byteStride" not in view
        )
        buf = np.ndarray(
            (a["count"], 3),
            dtype="<f4",
            buffer=data,
            offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
        )
        if field == "POSITION":
            buf *= scale
        else:
            buf /= scale
            buf /= np.linalg.norm(buf, axis=1)[:, None]
        a.update(min=buf.min(0).tolist(), max=buf.max(0).tolist())
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON"
        )
        + text
        + src[20 + n : 28 + n]
        + data
    )


def calibrate(here):
    import numpy as np
    import trimesh

    folder = here / "phone_mesh" / CAN
    info = json.loads((folder / "info.json").read_text())
    if "capacity_review" in info:
        return
    p = json.loads((folder / "physics.json").read_text())
    ply = folder / p["mesh"]["file"]
    if (
        info["xyz_mm"] != [57.0, 57.0, 116.0]
        or p["mesh"]["sha256"]
        != "2cdb5b411d4617bffa2cbb08db6f54ffb50691b60bffcc254c84cdb438fecd16"
    ):
        raise ValueError("饮料罐源几何已改变，请核对容量与尺度")
    # 330 mL is legible in p5. A 253.5 mL outer surface cannot hold this volume.
    note = "照片 p5 标注 330 mL。沿用估计高度 116 mm，直径取同容量近等高标准罐的 66 mm，未实测。逐视角对照和 IoU 保留原 57 mm 拟合记录。"
    info.update(
        capacity_review={
            "label_ml": 330,
            "original_mm": info["xyz_mm"],
            "source": SOURCE,
            "note": note,
        },
        scale_source="capacity_review",
        scale_from="height",
        xyz_mm=[66.0, 66.0, 116.0],
        measurement_deltas_mm={"width": 9.0, "height": 0.0},
    )
    info["dimensions"].update(width_mm=66.0, depth_mm=66.0)
    info["geometry_notes"] += " " + note
    ratio = 66 / 57
    info["max_horizontal_width_mm"] *= ratio
    suff = info.pop("metres_per_fit_unit")
    info["metres_per_fit_unit_xyz"] = [suff * ratio, suff * ratio, suff]
    m = trimesh.load(ply, process=False)
    m.apply_scale([ratio, ratio, 1])
    m.export(ply)
    m = trimesh.load(ply, process=False)
    assert m.is_volume and m.volume > 330e-6
    m.export(folder / "surface.obj", digits=11, include_normals=False)
    glb = folder / (CAN + ".glb")
    scale_glb(glb, [ratio, 1, ratio])
    obj = folder / (CAN + ".obj")
    lines = obj.read_text().splitlines()
    for idx, line in enumerate(lines):
        if line.startswith(("v ", "vn ")):
            key, *coord = line.split()
            v = np.array(coord, float)
            if key == "v":
                v *= [ratio, ratio, 1]
            else:
                v /= [ratio, ratio, 1]
                v /= np.linalg.norm(v)
            lines[idx] = key + " " + " ".join(f"{x:.10f}" for x in v)
    obj.write_text("\n".join(lines) + "\n")
    p["mesh"].update(
        volume_m3=m.volume,
        dimensions_mm=info["xyz_mm"],
        scale_from="height",
        sha256=hashlib.sha256(ply.read_bytes()).hexdigest(),
        com_uniform_m=m.center_mass.tolist(),
        inertia_per_kg_m2=(m.moment_inertia / m.volume).tolist(),
        sphericity=(36 * np.pi * m.volume**2) ** (1 / 3) / m.area,
    )
    p["geometry"] = p["mesh"]
    p["visual_sha256"] = hashlib.sha256(glb.read_bytes()).hexdigest()
    p["review"].append(note)
    p["warnings"] = p["review"]
    rho = p["selected"]["mass_kg"] / m.volume
    p["density_kg_m3"] = p["estimated"]["density_kg_m3"] = p["genesis"][
        "density_kg_m3"
    ] = p["genesis"]["rigid_material"]["rho"] = rho
    for file, data in [
        ("physics.json", p),
        ("info.json", info),
        ("genesis.json", p["genesis"]),
    ]:
        save(folder / file, data)
    summary = json.loads((here / "summary.json").read_text())
    entry = next(x for x in summary["results"] if x["name"] == CAN)
    entry.update(
        original_dimensions=entry["dimensions"],
        dimensions=info["dimensions"],
        notes=info["geometry_notes"],
    )
    save(here / "summary.json", summary)
    out = here / "parameters.json"
    params = json.loads(out.read_text())
    entry = next(x for x in params["objects"] if x["name"] == CAN)
    entry.update(density_kg_m3=round(rho, 2), review=entry["review"] + "。" + note)
    save(out, params)
    with (here / "parameters.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=params["objects"][0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(params["objects"])
    view = here / "views" / CAN / "model.js"
    if view.is_file():
        name, _old, tail = view.read_text().rsplit('"', 2)
        view.write_text(
            name + '"' + base64.b64encode(glb.read_bytes()).decode() + '"' + tail
        )
