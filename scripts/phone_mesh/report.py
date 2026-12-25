"""Inspect matched views, clay renderings, metrics and a self-contained GLB viewer."""

import base64
import json
from pathlib import Path

import numpy as np
from evaluate import evaluate, studio
from PIL import Image, ImageDraw, ImageFont


def ncc_text(scores):
    value = scores["texture_ncc"]
    return "N/A" if value is None else f"{value:.3f}"


def viewer(root, cfg, results):
    source = Path(__file__).with_name("viewer.html").read_text()
    source = source.replace(
        "__MESH_RENDERER__", Path(__file__).with_name("renderer.js").read_text()
    )
    blobs = []
    items = []
    for label, folder in [
        ("release", "asset"),
        ("direct", "benchmark/direct"),
        ("optimized", "benchmark/optimized"),
    ]:
        location = root / folder
        glb = (location / (cfg["asset_name"] + ".glb")).read_bytes()
        same = label == "optimized" and not cfg["release_extra_photos"]
        blobs.append(None if same else base64.b64encode(glb).decode())
        info = json.loads((location / "info.json").read_text())
        size = " × ".join(f"{v:.1f}" for v in info["xyz_mm"]) + " mm  ·  估算尺寸"
        if label == "release":
            added = "、".join(cfg["release_extra_photos"])
            score = f"{info['geometry']['triangles']:,} 个三角形   ·   纹理 {info['texture_px'][0]} × {info['texture_px'][1]}"
            note = (
                f"交付版与优化版共用几何。评测后加入 {added} 补充纹理。尺寸按估计高度等比换算。"
                if added
                else "交付版与优化版共用几何和纹理。"
            )
        else:
            m = results[label]["mean"]
            score = f"留出视角平均 IoU  {m['iou']:.2%}　·　纹理 NCC  {ncc_text(m)}"
            note = (
                "固定旋转轮廓，只调整位置和统一尺度。"
                if label == "direct"
                else "利用多视角轮廓和稀疏三维点优化非对称形状。"
            ) + " 两版使用同一组相机和贴图素材。"
        if cfg.get("method") == "orbit":
            dim = info["dimensions"]
            size = f"最大宽 {dim['width_mm']:.1f}　深 {dim['depth_mm']:.1f}　高 {dim['height_mm']:.1f} mm"
            if info["scale_from"] == "unscaled":
                size += "　·　占位尺寸"
            if label == "release":
                note = "交付版采用优化后的几何和贴图。"
                if info["scale_from"] != "unscaled":
                    key = info["scale_from"]
                    axis = {"height": "高", "width": "最大宽", "depth": "深"}[key]
                    note += f"按填写的{axis} {dim[key + '_mm']:g} mm 等比定标。"
                else:
                    note += "未提供尺寸，暂用 100 mm 宽度。"
                if info.get("measurement_deltas_mm"):
                    for axis, delta in info["measurement_deltas_mm"].items():
                        if axis == info["scale_from"]:
                            continue
                        label_cn = {"height": "高", "width": "最大宽", "depth": "深"}[
                            axis
                        ]
                        note += f"{label_cn}与填写值相差 {delta:+.1f} mm。"
                if info.get("mass_g") is not None:
                    note += f"记录质量 {info['mass_g']:g} g。"
            elif cfg.get("geometry") in ("guided", "outline"):
                note = (
                    "按尺寸和形状参数建立初始网格。"
                    if label == "direct"
                    else "在固定外形尺寸下迭代拟合训练视角轮廓。"
                )
            elif cfg.get("geometry") == "hull":
                note = (
                    "按多视角轮廓交集建立粗网格。"
                    if label == "direct"
                    else "逐级细化轮廓交集，用局部稀疏三维点约束表面，按训练轮廓重合度选取网格。"
                )
            elif label == "direct":
                note = (
                    "从多张照片的轮廓估计中心线和初始截面。"
                    if cfg.get("geometry") == "sweep"
                    else "从视频投影估计轴比，以椭球作为初始模型。"
                )
            else:
                evidence = (
                    "轮廓和稀疏三维点" if cfg.get("camera_method") == "sfm" else "轮廓"
                )
                note = (
                    f"用训练视角的{evidence}迭代修正曲面。两版使用相同相机和贴图素材。"
                )
        if cfg.get("geometry") in ("guided", "outline"):
            size = size.replace("最大宽", "宽")
            if label == "release":
                note = (
                    "静态对比图按实体显示，旋转模型可查看近似透明效果。"
                    if "tint_rgb" in cfg.get("appearance", {})
                    else "采用拟合后的网格与照片贴图。尺寸按输入的轴向估计值约束。"
                )
                if cfg["geometry"] == "outline":
                    note = cfg["guide_notes"]
                    if not cfg["measurements"].get("depth_mm"):
                        note += "深度未实测。"
            if cfg.get("fixed_shape") and label != "release":
                note = "固定同一网格，仅拟合相机。"
            if label == "release" and "transparent_profile" in cfg.get(
                "appearance", {}
            ):
                note = "按直立静置状态显示瓶壁和水位，未模拟折射或液体流动。"
            if info.get("mass_g") is not None:
                size += f"　·　{info['mass_g']:g} g"
        items.append({"size": size, "score": score, "note": note})
    meta = {
        "radius": max(json.loads((root / "asset/info.json").read_text())["xyz_mm"])
        * 0.00052,
        "items": items,
        "pitch": cfg.get("pitch", 1.16 if cfg.get("geometry") == "sweep" else 0.48),
    }
    html = source.replace("__VIEW_INFO__", json.dumps(meta)).replace(
        "__PACKED_ASSETS__", json.dumps(blobs)
    )
    import html as markup

    title = cfg.get("measurements", {}).get("name") or cfg["asset_name"]
    html = html.replace("__NAME__", markup.escape(title))
    panels = []
    for name, label, hint in [
        (
            "v1_vs_v2.jpg",
            "两次重建对比",
            "同一批输入，比较 v1 和 v2 各自的优化版。下方留出视角单独比较本次拟合前后。",
        ),
        (
            "comparison.jpg",
            "留出视角",
            "邻近视频帧，位姿由前后帧插值。分数反映二维重投影一致性。"
            if cfg.get("method") == "orbit"
            else "使用固定相机比较两版重建。",
        ),
        ("photos.jpg", "已配准照片", "这些照片参与了重建，供检查纹理与轮廓。"),
        (
            "work/masks.jpg",
            "轮廓检查",
            "按帧编号查看分割边界。请留意背景、手部、遮挡与出画。",
        ),
    ]:
        path = root / name
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode()
            panels.append(
                f'<details><summary>{label}</summary><p>{hint}</p><img alt="{label}" src="data:image/jpeg;base64,{b64}"></details>'
            )
    warnings = ""
    if (root / "quality.json").exists():
        warnings = " ".join(json.loads((root / "quality.json").read_text())["warnings"])
    html = html.replace("__CHECKS__", markup.escape(warnings)).replace(
        "__PANELS__", "".join(panels)
    )
    (root / "viewer.html").write_text(html)


def comparison(root, cfg, results, training=False):
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans"

    def font(size, bold=False):
        try:
            return ImageFont.truetype(
                font_path + ("-Bold" if bold else "") + ".ttf", size
            )
        except OSError:
            return ImageFont.load_default(size)

    hold = cfg["holdout"]
    bg = "#f3f4f2"
    canvas = Image.new("RGB", (1224, 218 + len(hold) * 296), bg)
    draw = ImageDraw.Draw(canvas)
    ink = "#203430"
    accent = "#157568"
    draw.text(
        (34, 23),
        "Registered stills  /  training views" if training else "Held-out views",
        font=font(33, True),
        fill=ink,
    )
    draw.text(
        (34, 73),
        "Identical camera poses and crop per row. Texture scores use the shared foreground.",
        font=font(19),
        fill=ink,
    )
    for i, (title, key) in enumerate(
        [
            ("Phone capture", None),
            (
                "Initial surface" if cfg.get("method") == "orbit" else "Direct profile",
                "direct",
            ),
            ("Optimized surface", "optimized"),
        ]
    ):
        color = accent if i == 2 else ink
        x = 158 + 350 * i
        draw.text((x, 122), title, font=font(23, True), fill=color)
        if key:
            m = results[key]["mean"]
            draw.text(
                (x, 158),
                f"Mean IoU {m['iou']:.2%}   NCC {ncc_text(m)}",
                font=font(17),
                fill=color,
            )
        else:
            draw.text((x, 158), "Observed RGB", font=font(17), fill=color)
    for row, k in enumerate(hold):
        y = 198 + row * 296
        draw.line((30, y, 1192, y), fill="#cbd4d0")
        draw.text((32, y + 103), k, font=font(22, True), fill=ink)
        draw.text(
            (32, y + 138),
            "Still" if k[0] == "p" else "Frame",
            font=font(17),
            fill=accent,
        )
        work = root / "work"
        mask = Image.open(work / f"masks/{k}.png")
        a, b, c, d = mask.getbbox()
        side = round(max(c - a, d - b) * 1.14)
        left, top = (a + c - side) // 2, (b + d - side) // 2
        for i, tag in enumerate(["rgb", "direct", "optimized"]):
            file = work / "rgb" / f"{k}.png" if i == 0 else work / f"{k}_{tag}.png"
            im = Image.open(file)
            tile = Image.new("RGB", (side, side), bg)
            tile.paste(im, (-left, -top))
            x = 157 + i * 350
            canvas.paste(
                tile.resize((254, 254), Image.Resampling.LANCZOS), (x + 25, y + 7)
            )
            s = (
                "Reference"
                if i == 0
                else f"IoU {results[tag][k]['iou']:.2%}    NCC {ncc_text(results[tag][k])}"
            )
            draw.text(
                (x + 152, y + 271),
                s,
                font=font(17),
                anchor="mm",
                fill=accent if i == 2 else ink,
            )
    canvas.save(root / ("photos.jpg" if training else "comparison.jpg"), quality=95)


def masks(work, keys):
    import cv2

    thumbs = []
    for key in keys:
        image = cv2.imread(str(work / f"rgb/{key}.png"))
        mask = cv2.imread(str(work / f"masks/{key}.png"), 0)
        h, w = mask.shape
        scale = 168 / max(h, w)
        size = (round(w * scale), round(h * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        co = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(image, co, -1, (107, 241, 59), 1, cv2.LINE_AA)
        board = np.full((194, 178, 3), 35, np.uint8)
        x, y = (178 - size[0]) // 2, (172 - size[1]) // 2
        board[y : y + size[1], x : x + size[0]] = image
        cv2.putText(board, key, (11, 188), 0, 0.52, (221, 244, 245), 1, cv2.LINE_AA)
        thumbs.append(board)
    thumbs += [board * 0 + 35] * (-len(thumbs) % 8)
    sheet = np.vstack([np.hstack(thumbs[i : i + 8]) for i in range(0, len(thumbs), 8)])
    cv2.imwrite(str(work / "masks.jpg"), sheet)


def report(root, cfg, data, tex, results):
    comparison(root, cfg, results)
    if cfg.get("method") == "orbit":
        from registration import scene
        from verify import load

        cams, _, _ = scene(root / "work")
        masks(root / "work", sorted(cams))
        selected = [k for k in cams if k.startswith("p") and k not in cfg["holdout"]]
        if selected:
            variants = {
                k: load(root / "benchmark" / k, cfg["asset_name"])
                for k in ("direct", "optimized")
            }
            train = dict(cfg, holdout=selected)
            scores = evaluate(root / "work", train, cams, variants)
            comparison(root, train, scores, training=True)
            (root / "benchmark/photos.json").write_text(
                json.dumps(scores, indent=2, allow_nan=False)
            )
    viewer(root, cfg, results)
    preview(root, cfg, data, tex)


def preview(root, cfg, data, tex):
    tiles = [
        studio(data, tex, a, b, 880, clay=clay, material=cfg.get("appearance"))
        for a, b, clay in (
            [
                (270, 75, False),
                (270, -69, False),
                (90, 21, False),
                (270, 10, False),
                (225, 45, False),
                (274, 65, True),
            ]
            if cfg.get("geometry") == "sweep" or cfg.get("pitch", 0) > 0.75
            else [
                (270, 23, False),
                (9, 18, False),
                (195, 38, False),
                (105, 5, False),
                (120, -68, False),
                (195, 42, True),
            ]
        )
    ]
    Image.fromarray(np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])).resize(
        (1800, 1200), Image.Resampling.LANCZOS
    ).save(root / "preview.jpg", quality=96)


if __name__ == "__main__":
    import argparse

    from mesh import load_fit
    from registration import scene

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    cfg = json.loads((root / "config.json").read_text())
    data = load_fit(
        np.load(root / "work/fit.npz"), "optimized", scene(root / "work")[2], cfg
    )
    report(
        root,
        cfg,
        data,
        np.array(Image.open(root / "asset/skin.png")),
        json.loads((root / "benchmark/metrics.json").read_text()),
    )
