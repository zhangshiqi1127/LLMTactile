"""离线三维预览采用单贴图代理，交付 GLB 保留源材质。"""

import base64
import html
import json
import struct

import numpy as np
import trimesh as tm
from catalog import HERE, INDEX, ROOT, SELECT, read
from PIL import Image


def credits():
    out = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>资产来源与署名</title><style>body{max-width:800px;margin:40px auto;padding:0 4%;color:#19323a;font:16px/1.8 system-ui}a{color:#126455}</style><a href="index.html">← 返回图册</a><h1>新增资产来源与署名</h1>',
        '<h2>SimSure-100K 与 Objaverse</h2><p>物理与放置记录来自 <a href="https://huggingface.co/datasets/3dailab/SimSure-100K">SimSure-100K</a>。以下模型均采用 <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。本项目统一坐标系，固定关节，计算组合惯量，替换接触系数并生成预览和单贴图版本。原作者未参与本项目。</p>',
    ]
    for i, v in read(INDEX).items():
        if "credit" in v:
            c = {k: html.escape(t) for k, t in v["credit"].items()}
            out.append(
                f'<p>{SELECT[i][1]} · <a href="{c["source"]}">{c["title"]}</a>　{c["author"]}</p>'
            )
    out.append(
        '<h2>YCB</h2><p>三阶魔方、泡沫砖来自 <a href="https://ycb-benchmarks.s3.amazonaws.com/index.html">The YCB Object and Model Set</a>，B. Calli、A. Singh、A. Walsman、S. Srinivasa、P. Abbeel、A. M. Dollar。<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。调整坐标轴并转换网格、贴图，生成碰撞、弹性和预览数据。</p><h2>Squash</h2><p>四类果蔬的扫描网格和类统计来自 <a href="https://cave.cs.columbia.edu/repository/Squash/downloads">Columbia CAVE · Squash</a>。本项目转换格式，生成体网格及预览。公开可下载不等于可任意再分发，请依原站授权使用。完整派生资产仅在本地生成。</p><a href="sources.json">原始文件索引</a> · <a href="README.md">参数资料</a></html>'
    )
    (HERE / "credits.html").write_text("".join(out))


def needs_double_sided(path):
    # OBJ 合并材质后无法再区分单面和双面。薄壳任一部分需要双面时保留两侧。
    with path.open("rb") as f:
        magic, version, _, size, chunk = struct.unpack("<4sIIII", f.read(20))
        if magic != b"glTF" or version != 2 or chunk != 0x4E4F534A:
            raise ValueError(f"无效 GLB 文件 {path}")
        doc = json.loads(f.read(size))
    return any(mat.get("doubleSided", False) for mat in doc.get("materials", []))


def generate(fresh):
    data = []
    for r in fresh:
        i = r["id"]
        m = tm.load(HERE / "assets" / i / "visual.obj", force="mesh", process=False)
        tex = m.visual.material.image.convert("RGB")
        # Resize only the interactive preview, never the full asset.
        tex.thumbnail((2048, 1024), Image.Resampling.LANCZOS)
        m.visual = tm.visual.TextureVisuals(
            uv=m.visual.uv,
            material=tm.visual.material.PBRMaterial(
                baseColorTexture=tex,
                metallicFactor=0.0,
                roughnessFactor=0.6,
                doubleSided=needs_double_sided(HERE / "assets" / i / "visual.glb"),
            ),
        )
        m.apply_transform(tm.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        _ = m.vertex_normals
        glb = m.export(file_type="glb", include_normals=True)
        data.append(
            {
                "name": r["name"],
                "note": r["feature"],
                "mm": r["grip_mm"],
                "mass": round(r["mass_g"], 2),
                "id": i,
                "yaw": float(np.deg2rad(SELECT[i][3] + 90)),
                "radius": float(np.linalg.norm(m.vertices, axis=1).max()),
                "model": base64.b64encode(glb).decode("ascii"),
            }
        )
    code = (ROOT / "scripts/phone_mesh/renderer.js").read_text()
    page = (
        (HERE / "viewer.html")
        .read_text()
        .replace("/*RENDERER*/", code)
        .replace("/*ITEMS*/[]", json.dumps(data, ensure_ascii=False))
    )
    (HERE / "interactive.html").write_text(page)
