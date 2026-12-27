"""静态尺寸参考，只比较轴向投影，不替代运动和接触验证。"""

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh as tm
from mesh import raster, sample_tex
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from risk_mvp.grasp.library import template
from scripts import render_48_equal_scale as ref


def pinch_gaps():
    # Project the vendor distal collision links along the template's closing axis.
    tree = ET.parse(ref.URDF)
    t = template("pinch")
    T = tm.transformations.translation_matrix(t["palm_offset_m"])
    T[:3, :3] = Rotation.from_quat(np.roll(t["palm_quaternion_wxyz"], -1)).as_matrix()
    gaps = {}
    for config in ["open_hand_rad", "closed_hand_rad"]:
        poses = {"right_hand_link": T}
        angles = iter(t[config])
        for j in tree.findall("joint"):
            P = poses[j.find("parent").get("link")] @ ref.transform_origin(
                j.find("origin")
            )
            if j.get("type") != "fixed":
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                P = P @ tm.transformations.rotation_matrix(next(angles), axis)
            poses[j.find("child").get("link")] = P
        a = []
        for n in ["right_hand_thumb_rota_link2", "right_hand_index_rota_link2"]:
            c = tree.find(f"./link[@name='{n}']/collision")
            m = tm.load(
                ref.HAND_MESHES / Path(c.find("geometry/mesh").get("filename")).name
            )
            a.append(
                tm.transform_points(
                    m.vertices, poses[n] @ ref.transform_origin(c.find("origin"))
                )[:, 0]
            )
        gaps[config.split("_")[0]] = round(float((a[0].min() - a[1].max()) * 1000), 2)
    return gaps


@lru_cache
def hand():
    return ref.render(ref.load_hand()[0])


def projection(visual, az, scale, tilt=None):
    m = tm.load(visual, force="mesh", process=False)
    phone = visual.suffix == ".glb"
    if phone:  # 手机 GLB 为 Y 向上，仿真 OBJ 为 Z 向上，长度均为米。
        m.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    a = np.deg2rad(az)
    right = np.array([-np.sin(a), np.cos(a), 0])
    front = np.array([np.cos(a), np.sin(a), 0])
    up = np.array([0, 0, 1])
    s, c = (
        (0.2431049, 0.97)
        if tilt is None
        else (np.sin(np.radians(tilt)), np.cos(np.radians(tilt)))
    )
    axes = np.stack([right, s * front - c * up, -c * front - s * up])
    screen = m.vertices @ axes.T * scale
    screen[:, :2] -= screen[:, :2].min(axis=0) - 3
    screen[:, 2] += 400
    w, h = np.ceil(screen[:, :2].max(axis=0)).astype(int) + 3
    uv = m.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    mat = m.visual.material
    texture = mat.baseColorTexture if phone else mat.image
    mask = None
    if phone and mat.alphaMode == "MASK":
        mask = np.asarray(texture.getchannel("A")) >= 255 * (mat.alphaCutoff or 0.5)
    depth, hits = raster(
        screen,
        np.asarray(m.faces),
        np.asarray(m.faces),
        np.c_[uv, m.vertex_normals @ axes.T],
        h,
        w,
        True,
        orthographic=True,
        cutout=mask,
    )
    blend = phone and mat.alphaMode == "BLEND"
    color = sample_tex(
        np.asarray(texture.convert("RGBA" if blend else "RGB")), hits[:, :, :2]
    )
    alpha = 255 * (depth < 1e4)
    normal = np.abs(hits[:, :, 4])
    if blend:
        # 透明瓶和薄托只作静态预览。用双层透射近似，保留轮廓的掠射反光。
        opacity = color[:, :, 3] / 255
        if mat.baseColorFactor is not None:
            opacity *= float(mat.baseColorFactor[3]) / 255
        alpha = alpha * (1 - (1 - opacity) ** 2 * (1 - 0.86 * (1 - normal) ** 2))
    shade = 0.68 + 0.32 * normal
    return Image.fromarray(
        np.dstack([np.clip(color[:, :, :3] * shade[..., None], 0, 255), alpha]).astype(
            "uint8"
        )
    )


def comparison(visual, az, path):
    image = projection(visual, az, ref.PXM)
    w, h = image.size
    out = Image.new("RGB", (648, 354), "#f4f7f8")
    hv = hand()
    out.paste(hv, ((334 - hv.width) // 2, 316 - hv.height), hv)
    out.paste(image, (480 - w // 2, 316 - h), image)
    draw = ImageDraw.Draw(out)
    draw.line([(14, 317), (634, 317)], fill="#ccd5d8")
    draw.line([(425, 335), (495, 335)], fill="#466474", width=2)
    draw.text((502, 328), "50 mm", fill="#466474")
    out.save(path, quality=91)


def progress_card(row, root, canvas):
    """沿用前 52 件的 1100 px/m，改变角度展示薄件的大面，不按物体缩放。"""
    from catalog import SELECT

    if row.get("new"):
        path = row["assets"]["visual_obj"]
        az, tilt = SELECT[row["id"]][3], None
    else:
        path = row["assets"]["path"]
        x, y, z = (row[k + "_mm"] for k in "xyz")
        az = -90 if x >= y else 0
        tilt = 60 if z < 0.7 * min(x, y) else 20
        if row["id"] == "paper_towel":
            az = 90
    image = projection(root / path, az, 1100 * 3, tilt)
    image = image.resize(
        tuple(round(a / 3) for a in image.size), Image.Resampling.LANCZOS
    )
    x, y = 466 - image.width // 2, 286 - image.height
    if x < 310 or x + image.width > canvas.width or y < 0:
        raise ValueError((row["id"], image.size))
    out = canvas.copy()
    out.paste(image, (x, y), image)
    return out
