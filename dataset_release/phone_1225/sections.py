"""对两个发布目录内的同名 PLY 做同轴、同尺度剖切，输出对照图。"""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = Path(__file__).resolve().parent
CASES = [
    ("soft_cup", "透明软杯", 1, 0, "保留开口、底板与卷边。细线加粗便于查看。"),
    ("folding_umbrella", "折叠伞", 0, -119, "从伞布末端横切。回折布层沿伞轴卷绕。"),
    ("folding_umbrella", "折叠伞", 1, 0, "沿长轴纵切。可见收紧带和布层的回折位置。"),
    (
        "sunflower_ornament",
        "向日葵",
        1,
        0,
        "沿盆中心纵切。盆口、底圈和两片拱叶单独成形。",
    ),
    ("wet_wipe", "湿巾", 1, 0, "穿过包装中心。两端逐渐压薄，保留封边。"),
    ("clip", "夹子", 2, 6, "横切钳口和金属弹簧。弹簧与夹臂之间保留间隙。"),
]


def cut(mesh, axis, offset, width, height):
    """Even-odd scan conversion preserves thin internal walls and holes."""
    dims = [i for i in range(3) if i != axis]
    normal = np.eye(3)[axis]
    # Avoid cutting exactly along a triangle edge on a symmetry plane.
    lines = trimesh.intersections.mesh_plane(
        mesh, normal, normal * (offset + 0.00001) / 1000
    )
    scale = min(np.array([width - 36, height - 36]) / mesh.extents[dims])
    xy = lines[:, :, dims] * [scale, -scale] + [width / 2, height / 2]
    x, y = xy[:, :, 0], xy[:, :, 1]
    image = np.zeros((height, width), np.uint8)
    for j in range(height):
        use = (y[:, 0] > j + 0.5) != (y[:, 1] > j + 0.5)
        a, b = x[use].T
        c, d = y[use].T
        hits = np.sort(np.rint(a + (j + 0.5 - c) * (b - a) / (d - c)).astype(int))
        if len(hits) % 2:
            raise ValueError("剖切得到未闭合边界")
        for l, r in hits.reshape(-1, 2):
            image[j, l:r] = 255
    return Image.fromarray(image)


def render(previous, current, font):
    sheet = Image.new("RGB", (1720, 2010), "#f2f3ee")
    draw = ImageDraw.Draw(sheet)

    def label(x, y, line, size=26, ink="#163534"):
        draw.text(
            (x, y),
            line,
            fill=ink,
            font=ImageFont.truetype(str(font), size, index=2),
            anchor="lm",
        )

    label(60, 70, "实物重建   /   新旧网格剖面对照", 50)
    label(
        62,
        137,
        "同一组沿同一平面剖切，比例一致。着色部分是模型实体，白色为空隙。未使用贴图或光照。",
        25,
    )
    for j, (name, title, axis, offset, desc) in enumerate(CASES):
        x = 50 + j % 2 * 820
        y = 201 + j // 2 * 586
        draw.rounded_rectangle((x, y, x + 800, y + 565), 22, fill="white")
        label(x + 33, y + 50, title, 33)
        label(x + 570, y + 52, "XYZ"[axis] + f" = {offset} mm", 23, "#55706c")
        wide = j in (2, 4)
        w, h = (728, 176) if wide else (368, 367)
        for k, (key, folder, color) in enumerate(
            [("上一版", previous, "#909b9c"), ("本轮", current, "#006c60")]
        ):
            path = folder / name / (name + "_surface.ply")
            if name == "soft_cup":
                key = ("外观截面", "力学截面")[k]
                path = current / name / ("soft_cup_surface.ply", "press_proxy.ply")[k]
            mesh = trimesh.load(path, process=False)
            if not mesh.is_volume:
                raise ValueError(name + " 网格未闭合")
            if not k:
                first = mesh.extents
            if name == "soft_cup":
                np.testing.assert_allclose(mesh.extents, first, atol=0.001)
            else:
                np.testing.assert_allclose(mesh.extents, first, atol=1e-6)
            u = x + 31 + (0 if wide else k * 385)
            v = y + 105 + (k * 198 if wide else 0)
            label(u + 4, v, key, 23, color)
            mask = cut(mesh, axis, offset, w * 3, h * 3).resize(
                (w, h), Image.Resampling.LANCZOS
            )
            if name == "soft_cup":
                mask = mask.filter(ImageFilter.MaxFilter(3))
            sheet.paste(color, (u, v + 16, u + w, v + 16 + h), mask)
        label(x + 32, y + 520, desc, 23)
    label(
        56,
        1981,
        "截面位置以包围盒中心为原点，使用局部坐标。折层、间距和内部轮廓由外观估计，未做断层扫描。",
        22,
        "#56706d",
    )
    sheet.save(current / "sections.png", optimize=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("previous", type=Path)
    ap.add_argument("--current", type=Path, default=HERE)
    ap.add_argument(
        "--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
    )
    render(**vars(ap.parse_args()))
