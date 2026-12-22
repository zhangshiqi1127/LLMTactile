"""Publish the current equal-scale gallery and local, file:// compatible 3D viewer."""

import argparse
import base64
import math
import shutil
import sys
from html import escape
from pathlib import Path

from build import DOC, HERE, ROOT, ROWS, read, write

sys.path.insert(0, str(ROOT))
PROGRESS = ROOT / "docs_progress"
GALLERY = PROGRESS / "img/dataset_52"
OLD = PROGRESS / "img/dataset_51"


def render(objects):
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from scripts.render_51_gallery_v1 import base, textured_card

    base.PXM = 1100.0
    GALLERY.mkdir(exist_ok=True)
    ref = Image.open(OLD / "new_21.webp").convert("RGB")
    axis = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    for o in objects:
        ident = o["id"]
        if ident not in ROWS:
            continue
        x, y, _ = o["parameters"]["bbox_mm"]["value"]
        theta = math.atan2(base.RIGHT[1], base.RIGHT[0]) - (
            0 if x >= y else math.pi / 2
        )
        rot = Rotation.from_euler("z", theta).as_matrix()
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
    old = read(OLD / "manifest.json")
    prev = {x["id"]: x for x in old["objects"]}
    records = []
    for o in objects:
        i = o["id"]
        if i in ROWS:
            row = {
                "id": i,
                "name": o["name"],
                "group": o["group"],
                "image": f"{i}.webp",
                "visual_source": o["asset_paths"]["path"],
                "method": "手机重建 GLB，Y 轴朝上转换为 Z 轴朝上",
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
    target = PROGRESS / "index.html"
    html = target.read_text()
    start = "  <!-- dataset-51-current-start -->"
    end = "  <!-- dataset-51-current-end -->"
    css = next(l for l in html.splitlines() if "<style>.gallery51{" in l)
    out = [
        start,
        """  <div class="sub-h" id="dataset-52"><span class="tag ms">当前数据</span><h3>52 件物体的外观与参数</h3></div>
  <p><b>27 件手机重建，25 件保留原仿真资产。</b>本次替换 7 件，新增喷雾瓶。含内容物饮料罐、香蕉毛绒玩具沿用空罐、毛绒兔的编号。原 12 训、3 测不变，其余 12 件实物暂未划分。</p>
  <p><a href="../dataset_release/52/index.html">8 件实物 · 三维模型与逐视角对照</a>　<a href="../dataset_release/52/textures.html">3 件贴图修订前后</a>　<a href="../dataset_release/52/manifest.json">52 件清单</a>　<a href="../dataset_release/52/interaction_candidates.json">27 件实物参数</a>　<a href="../dataset_release/52/damage-ranking.json">损伤区间</a></p>
  <p class="note">食指 μ 只对应实物和食指间的滑动，空项表示没有采用配对估计。软体 E 是等效值，泊松比为假设。损伤力为仿真区间。新毛绒玩具摩擦仅一组，梨的等效密度偏高。新资产尚未验证整手抓取。</p>
  <!-- dataset-51-gallery-start -->
  <div class="sub-h" id="dataset-51-gallery"><span class="tag ms">当前外观</span><h3>52 件物体与 XHand 尺寸对照</h3></div>
  <p>所有卡片使用相同正交比例，左侧为零位姿机械手。点击本轮 8 件物体可旋转查看模型，其他卡片可查看大图。</p>""",
        css,
    ]
    for group in dict.fromkeys(o["group"] for o in objects):
        pairs = [(o, r) for o, r in zip(objects, records) if o["group"] == group]
        out.append(f'<h4>{group} · {len(pairs)} 件</h4><div class="gallery51">')
        for o, r in pairs:
            i = o["id"]
            src = (GALLERY / r["image"]).resolve().relative_to(PROGRESS)
            link = (
                "../dataset_release/52/index.html#" + ROWS[i][0] if i in ROWS else src
            )
            badge = "<b>手机重建</b> " if o.get("source_package") else ""
            out.append(
                f"""<figure><a href="{link}"><img loading="lazy" src="{src}" alt="{escape(o["name"])}与 XHand 等比例外观"></a><figcaption>{badge}{escape(o["name"])}<span>{val(o, "bbox_mm", 1)} mm · {val(o, "mass_g")} g</span></figcaption></figure>"""
            )
        out.append("</div>")
    out.append("""  <!-- dataset-51-gallery-end -->
  <div class="sub-h"><span class="tag ms">参数</span><h3>52 件物体的仿真设置</h3></div>
  <div class="tw" style="overflow-x:auto"><table><thead><tr><th>物体</th><th>资产</th><th>尺寸 mm</th><th>质量 g</th><th>参考摩擦</th><th>食指 μ</th><th>E kPa</th><th>泊松比</th><th>密度 kg/m³</th><th>损伤力 N</th></tr></thead><tbody>""")
    for o in sorted(
        objects, key=lambda o: sum(o["parameters"]["damage_force_N"]["value"])
    ):
        note = " | ".join(
            k + " " + str(v["kind"]) for k, v in o["parameters"].items() if v
        )
        name = escape(o["name"])
        if o["id"] in ROWS:
            name = f"""<a href="../dataset_release/52/index.html#{ROWS[o["id"]][0]}">{name}</a>"""
        cells = [
            name,
            ("手机" if o.get("source_package") else "原版")
            + (" · 软" if o["representation"] == "deformable_candidate" else " · 刚"),
            val(o, "bbox_mm", 1),
            val(o, "mass_g"),
            "—" if o["id"] == "phone_spray_bottle" else val(o, "reference_friction", 3),
            val(o, "xhand_contact_friction", 3),
            val(o, "young_modulus_kPa"),
            val(o, "poisson_ratio"),
            val(o, "density_kg_m3", 1),
            val(o, "damage_force_N"),
        ]
        out.append(
            f'<tr title="{escape(note)}"><td>' + "</td><td>".join(cells) + "</td></tr>"
        )
    out.extend(["</tbody></table></div>", end])
    target.write_text(
        html[: html.index(start)] + "\n".join(out) + html[html.index(end) + len(end) :]
    )


def page(objects):
    import json

    rows = []
    summaries = {row["name"]: row for row in read(HERE / "summary.json")["results"]}
    for o in objects:
        if o["id"] not in ROWS:
            continue
        n = ROWS[o["id"]][0]
        p = read(ROOT / o["asset_paths"]["physics"])
        q = summaries[n]
        indent = p["press"]["indentation"] if p["press"] else None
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
                "nu": val(o, "poisson_ratio"),
                "groups": p["sliding"]["groups"],
                "review": p["review"],
                "prior": o.get("replaced_baseline", {}).get("name"),
                "version": q["id"],
                "iou": q["fitted"]["iou"],
                "holdout": q["holdout_count"],
                "texture": q["texture"],
                "note": q["notes"],
                "curve": {
                    "load": indent["load_N"],
                    "test": indent["test_mm"],
                    "pred": indent["predicted_mm"],
                    "err": p["press"]["summary"]["E_test_mae_mm"],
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
