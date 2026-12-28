"""从本地两版 GLB 和本轮拟合相机生成对照图。照片只写入离线目录。"""

import json
from pathlib import Path

import numpy as np
import trimesh
from evaluate import studio_camera
from PIL import Image
from registration import Camera, scene

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def visual(folder, name, units):
    mesh = trimesh.load(folder / (name + ".glb"), force="mesh", process=False)
    # Each release is centred on the box in metres. Project both through the
    # same current camera, independent of their original fitting scales.
    # UV seams duplicate vertices. Preserve the exported smooth normals.
    normals = mesh.vertex_normals[:, [0, 2, 1]] * [1, -1, 1]
    mesh.vertices = (
        mesh.vertices[:, [0, 2, 1]] * [1, -1, 1] / units["metres_per_fit_unit"]
        + units["center_in_fit_coordinates"]
    )
    mesh.vertex_normals = normals
    uv = mesh.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    tex = np.asarray(mesh.visual.material.baseColorTexture)
    style = read(folder / "reconstruction.json")["appearance"]
    return (mesh, None, mesh.faces, uv, None), tex, style


def triptychs(work, previous, current, name, side=560):
    dest = current / name
    units = read(dest / "info.json")
    old = read(previous / name / "info.json")
    if not np.allclose(units["xyz_mm"], old["xyz_mm"]):
        raise ValueError(name + " 两次外形尺寸不同，请检查坐标轴")
    models = [visual(loc / name, name, units) for loc in (previous, current)]
    cameras, _, _ = scene(work)
    keys = []
    for k, cam in cameras.items():
        if not k.startswith("p"):
            continue
        with Image.open(work / "masks" / (k + ".png")) as mask:
            a, b, c, d = mask.getbbox()
        length = round(max(c - a, d - b) * 1.19)
        left, top = (a + c - length) // 2, (b + d - length) // 2
        t = side / length
        intrinsic = np.array([[t, 0, -left * t], [0, t, -top * t], [0, 0, 1]]) @ cam.K
        view = Camera(k, intrinsic, cam.R, cam.C)
        with Image.open(work / "rgb" / (k + ".png")) as im:
            photo = Image.new("RGB", (length, length), "#f4f4f0")
            photo.paste(im, (-left, -top))
        photo.resize((side, side), Image.Resampling.LANCZOS).save(
            dest / f"{k}_photo.jpg", quality=93
        )
        for label, (data, tex, style) in zip(("before", "after"), models, strict=True):
            tile = studio_camera(data, tex, view, side, material=style)
            Image.fromarray(tile).save(dest / f"{k}_{label}.jpg", quality=94)
        keys.append(k)
    if not keys:
        raise ValueError(name + " 无可用的实拍相机")
    return sorted(keys, key=lambda k: int(k[1:]))


def write_comparison(source, previous, target, rows):
    entries = []
    for r in rows:
        if not (previous / r["name"] / "info.json").exists():
            continue
        keys = triptychs(source / r["version"] / "work", previous, target, r["name"])
        views = read(target / r["name"] / "reconstruction.json")["views"]
        primary = next((f"p{v['photo']}" for v in views if "photo" in v), keys[0])
        entries.append(
            {k: r[k] for k in ("name", "label", "notes")}
            | {
                "keys": keys,
                "first": primary if primary in keys else keys[0],
                "changed": read(previous / r["name"] / "physics.json")["visual_sha256"]
                != read(target / r["name"] / "physics.json")["visual_sha256"],
            }
        )
    content = json.dumps(entries, ensure_ascii=False).replace("<", "\\u003c")
    (target / "compare.html").write_text(
        (HERE / "compare_template.html").read_text().replace("__ENTRIES__", content)
    )
