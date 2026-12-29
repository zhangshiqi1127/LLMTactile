"""Publish the current equal-scale gallery and local, file:// compatible 3D viewer."""

import argparse
import base64
import json
import math
import shutil
import sys
from pathlib import Path

from build import BOWL, DOC, HERE, ROOT, ROWS, read, write

sys.path.insert(0, str(ROOT))
PROGRESS = ROOT / "docs_progress"
GALLERY = PROGRESS / "img/dataset_52"
OLD = PROGRESS / "img/dataset_51"


FRONT = {"new_09": -90, "new_28": 0}


def bowl_card(o, scale):
    """Interpolate lighting on the original bowl using the active MJCF tint."""
    import xml.etree.ElementTree as ET

    import numpy as np
    import trimesh
    from PIL import Image
    from scipy.spatial.transform import Rotation

    sys.path.insert(0, str(ROOT / "scripts/phone_mesh"))
    from mesh import raster

    sys.path.pop(0)
    mat = ET.parse(ROOT / o["asset_paths"]["path"]).find("asset/material")
    tint = np.fromstring(mat.get("rgba"), sep=" ")[:3]
    mesh = trimesh.load(ROOT / o["asset_paths"]["visual_obj"], force="mesh")
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    rot = Rotation.from_euler("x", -60, degrees=True).as_matrix()
    xyz = mesh.vertices @ rot.T
    xy = xyz[:, :2] * [scale, -scale]
    xy = xy - xy.min(0) + 3
    w, h = np.ceil(xy.max(0)).astype(int) + 4
    normal = mesh.vertex_normals @ rot.T
    light = np.array([-0.52, 0.65, 0.55])
    half = light + [0, 0, 1]
    surface = np.stack([normal @ light, normal @ (half / np.linalg.norm(half))], axis=1)
    z, attr = raster(
        np.c_[xy * 4, 1 - xyz[:, 2]],
        mesh.faces,
        mesh.faces,
        surface,
        h * 4,
        w * 4,
        True,
        True,
    )
    diffuse = 0.78 + 0.36 * attr[:, :, 0]
    highlight = np.maximum(attr[:, :, 1], 0) ** 24 * float(mat.get("specular"))
    rgb = 255 * np.clip(diffuse[:, :, None] * tint + highlight[:, :, None], 0, 1)
    rgba = np.dstack([rgb, 255 * (z < 1e5)]).astype("uint8")
    return Image.fromarray(rgba).resize((w, h), Image.Resampling.LANCZOS)


def render(objects):
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from scripts.render_51_gallery_v1 import base, textured_card

    base.PXM = 1100.0
    GALLERY.mkdir(exist_ok=True)
    ref = Image.open(OLD / "new_21.webp").convert("RGB")
    axis = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    for o in objects:
        ident = o["id"]
        if ident not in ROWS and ident != BOWL:
            continue
        x, y, _ = o["parameters"]["bbox_mm"]["value"]
        theta = math.atan2(base.RIGHT[1], base.RIGHT[0]) - (
            0 if x >= y else math.pi / 2
        )
        rot = Rotation.from_euler("z", theta).as_matrix()
        if ident == BOWL:
            card = bowl_card(o, base.PXM)
        else:
            if ident in FRONT:
                # Print reads upright and the embroidered face faces the camera.
                rot = (
                    np.array([base.RIGHT, base.UP, base.DEPTH]).T
                    @ Rotation.from_euler("z", FRONT[ident], degrees=True).as_matrix()
                )
            card = textured_card(ROOT / o["asset_paths"]["path"], rot @ axis)
        image = Image.new("RGB", ref.size, "#f4f7f8")
        image.paste(ref.crop((0, 0, 310, ref.height)), (0, 0))
        ox = 466 - card.width // 2
        if ox < 310 or ox + card.width > ref.width or card.height > 286:
            raise ValueError((ident, card.size))
        image.paste(card, (ox, 286 - card.height), card)
        image.save(GALLERY / f"{ident}.webp", quality=93)
        print(ident, card.size, flush=True)


def publish_previews(batch):
    import json

    for item in read(HERE / "summary.json")["results"]:
        name = item["name"]
        src = batch.parent / item["id"]
        folder = HERE / "views" / name
        folder.mkdir(exist_ok=True, parents=True)
        for file in ("comparison.jpg", "photos.jpg", "preview.jpg"):
            shutil.copyfile(src / file, folder / file)
        # Same GLB as the download, wrapped to support double-click without a web server.
        view = (src / "viewer.html").read_text()
        meta = json.loads(view.split(", info=", 1)[1].split(";\n", 1)[0])
        glb = (HERE / "phone_mesh" / name / (name + ".glb")).read_bytes()
        asset = base64.b64encode(glb).decode()
        (folder / "model.js").write_text(
            'showModel("'
            + name
            + '","'
            + asset
            + '",'
            + str(meta["radius"])
            + ","
            + str(meta["pitch"])
            + ");\n"
        )


def val(o, key, precision=2):
    attr = o["parameters"].get(key)
    if not attr or attr["value"] is None:
        return "—"
    x = attr["value"]
    if isinstance(x, list):
        return (" × " if key == "bbox_mm" else "–").join(
            f"{a:.{precision}f}".rstrip("0").rstrip(".") for a in x
        )
    return f"{x:.{precision}f}"


def progress(objects):
    """只更新本批图片清单，进度页由百件发布流程统一生成。"""
    old = read(OLD / "manifest.json")
    prev = {x["id"]: x for x in old["objects"]}
    records = []
    for o in objects:
        i = o["id"]
        if i in ROWS or i == BOWL:
            row = {
                "id": i,
                "name": o["name"],
                "group": o["group"],
                "image": f"{i}.webp",
                "visual_source": o["asset_paths"]["path"],
                "method": "原始碗体与青绿色材质"
                if i == BOWL
                else "正面正交投影"
                if i in FRONT
                else "手机重建 GLB，Y 轴朝上转换为 Z 轴朝上",
                "bbox_mm": o["parameters"]["bbox_mm"]["value"],
            }
        else:
            row = prev[i].copy()
            if row["visual_source"] != o["asset_paths"]["path"]:
                raise ValueError(i)
            row["image"] = "../dataset_51/" + row["image"]
        records.append(row)
    write(
        GALLERY / "manifest.json",
        {"source": str(DOC), "scale": old["scale"], "objects": records},
    )


def page(objects):
    rows = []
    summaries = {row["name"]: row for row in read(HERE / "summary.json")["results"]}
    for o in objects:
        if o["id"] not in ROWS:
            continue
        n = ROWS[o["id"]][0]
        p = read(ROOT / o["asset_paths"]["physics"])
        q = summaries[n]
        indent = p["press"]["indentation"] if p["press"] else None
        cfg = read(ROOT / o["asset_paths"]["genesis"])["identification"]
        select = cfg["elastic"]["reference_check"] if indent else None
        rows.append(
            {
                "id": o["id"],
                "name": n,
                "title": o["name"],
                "dim": val(o, "bbox_mm", 1),
                "mass": val(o, "mass_g"),
                "mu": val(o, "xhand_contact_friction", 3),
                "density": val(o, "density_kg_m3", 1),
                "damage": val(o, "damage_force_N"),
                "E": val(o, "young_modulus_kPa"),
                "nu": val(o, "poisson_ratio", 3),
                "groups": p["sliding"]["groups"],
                "review": p["review"]
                + (
                    [cfg["damage_review"]["notes"]]
                    if cfg["damage_kind"] == "literature_scenario"
                    else []
                ),
                "prior": o.get("replaced_baseline", {}).get("name"),
                "version": q["id"],
                "iou": q["fitted"]["iou"],
                "holdout": q["holdout_count"],
                "texture": q["texture"],
                "note": q["notes"],
                "curve": {
                    "load": indent["load_N"],
                    "test": indent["test_mm"],
                    "pred": select["candidate_mm"]
                    if select["adopt"]
                    else select["original_mm"],
                    "err": cfg["elastic"]["selected_check_mae_mm"],
                    "nu": p["press"]["nu_range"],
                }
                if indent
                else None,
            }
        )
    source = (HERE / "template.html").read_text()
    js = (ROOT / "scripts/phone_mesh/renderer.js").read_text()
    (HERE / "index.html").write_text(
        source.replace("__RENDERER__", js).replace(
            "__ROWS__", json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
        )
    )


def evidence_page(objects):
    obs = read(HERE / "observations.json")
    phone = {
        r["dataset_id"]: sid
        for sid, r in read(HERE / "interaction_candidates.json")["objects"].items()
    }
    cards = {r["id"]: r["image"] for r in read(GALLERY / "manifest.json")["objects"]}
    rows = []
    for o in objects:
        i = o["id"]
        sid = phone.get(i)
        cfg = read(ROOT / o["asset_paths"]["genesis"])["identification"]
        rows.append(
            {
                "id": i,
                "name": o["name"],
                "mass": val(o, "mass_g"),
                "bbox": val(o, "bbox_mm", 1),
                "rho": val(o, "density_kg_m3", 1),
                "img": cards[i],
                "sid": sid,
                "slide": cfg["contact_index"],
                **({"sim_mu": cfg["simulation_friction"]["value"]} if "simulation_friction" in cfg else {}),
                "ref": None
                if i == "phone_spray_bottle"
                else o["parameters"]["reference_friction"]["value"],
                "pairs": obs["sliding"].get(sid, []),
                "material": cfg["elastic"],
                "damage": cfg["damage_review"],
                "trace": cfg["press_trace"],
                "review": cfg["review"],
            }
        )
    text = json.dumps(
        rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    (HERE / "evidence.html").write_text(
        (HERE / "evidence_template.html").read_text().replace("__DATA__", text)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=Path)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    objects = read(HERE / "manifest.json")["objects"]
    if args.mesh:
        publish_previews(args.mesh)
    if args.render:
        render(objects)
    progress(objects)
    page(objects)
    evidence_page(objects)
