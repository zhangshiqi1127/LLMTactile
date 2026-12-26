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


def comparison(visual, az, path):
    m = tm.load(visual, force="mesh", process=False)
    # Same tilt, orthographic scale and ground line as the reference hand.
    a = np.deg2rad(az)
    right = np.array([-np.sin(a), np.cos(a), 0])
    front = np.array([np.cos(a), np.sin(a), 0])
    up = np.array([0, 0, 1])
    axes = np.stack(
        [right, 0.2431049 * front - 0.97 * up, -0.97 * front - 0.2431049 * up]
    )
    screen = m.vertices @ axes.T * ref.PXM
    screen[:, :2] -= screen[:, :2].min(axis=0) - 3
    screen[:, 2] += 400
    w, h = np.ceil(screen[:, :2].max(axis=0)).astype(int) + 3
    uv = m.visual.uv.copy()
    uv[:, 1] = 1 - uv[:, 1]
    depth, hits = raster(
        screen,
        np.asarray(m.faces),
        np.asarray(m.faces),
        np.c_[uv, m.vertex_normals @ axes.T],
        h,
        w,
        True,
        orthographic=True,
    )
    color = sample_tex(
        np.asarray(m.visual.material.image.convert("RGB")), hits[:, :, :2]
    )
    shade = 0.68 + 0.32 * np.abs(hits[:, :, 4])
    image = Image.fromarray(
        np.dstack(
            [np.clip(color * shade[..., None], 0, 255), 255 * (depth < 1e4)]
        ).astype("uint8")
    )
    out = Image.new("RGB", (648, 354), "#f4f7f8")
    hv = hand()
    out.paste(hv, ((334 - hv.width) // 2, 316 - hv.height), hv)
    out.paste(image, (480 - w // 2, 316 - h), image)
    draw = ImageDraw.Draw(out)
    draw.line([(14, 317), (634, 317)], fill="#ccd5d8")
    draw.line([(425, 335), (495, 335)], fill="#466474", width=2)
    draw.text((502, 328), "50 mm", fill="#466474")
    out.save(path, quality=91)
