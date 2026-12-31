"""生成按损伤力排序的离线对照表，保留原有和本次初估的区别。"""

import csv
import json
from decimal import Decimal
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def preview_box(path):
    """原图左侧有手，按右侧物体边界居中展示，忽略图框和背景压缩噪声。"""
    if not path.startswith("docs_progress/"):
        return None
    with Image.open(HERE.parents[1] / path) as im:
        w, h = im.size
        right = np.asarray(im.crop((w // 2 + 6, 6, w - 6, h - 6)).convert("RGB"), int)
    y, x = np.nonzero(np.abs(right - right[4, 4]).max(axis=2) > 32)
    if not len(x):
        return None
    return [
        w,
        h,
        int(x.min()) + w // 2 + 6,
        int(y.min()) + 6,
        int(np.ptp(x)) + 1,
        int(np.ptp(y)) + 1,
    ]


def write_rankings(data):
    # 可编辑初估表包含 33 件手机重建和 15 件仿真物体，不能只按 new 字段判断。
    with (HERE / "damage_priors.csv").open(encoding="utf-8-sig", newline="") as f:
        header, *priors = csv.reader(f)
    edits = {row[0]: dict(zip(header, row, strict=True)) for row in priors}
    if len(edits) != len(priors) or header[:4] != [
        "id",
        "name",
        "damage_low_N",
        "damage_high_N",
    ]:
        raise ValueError("初估表表头或编号错误")
    ranked, pending = [], []
    for obj in data:
        key = obj["id"]
        lo, hi = obj["damage_low_N"], obj["damage_high_N"]
        if lo is None and hi is None:
            pending.append(obj["name"])
            continue
        if not (lo and hi and 0 < lo < hi):
            raise ValueError(key + " 的损伤区间无效")
        settings = HERE.parents[1] / obj["settings"]
        info = json.loads(settings.read_text(encoding="utf-8"))["identification"]
        review = info["damage_review"]
        if (
            info.get("damage_N", info.get("damage_force_N")) != [lo, hi]
            or review["range_N"] != [lo, hi]
            or review["criterion"] != obj["damage_criterion"]
            or review["basis"] != obj["damage_basis"]
        ):
            raise ValueError(key + " 仿真配置与排序依据未同步")
        if key in edits:
            row = edits[key]
            if (
                row["name"],
                float(row["damage_low_N"]),
                float(row["damage_high_N"]),
            ) != (obj["name"], lo, hi):
                raise ValueError(key + " 初估表和清单未同步")
        ranked.append(
            {
                "id": key,
                "name": obj["name"],
                "low": lo,
                "high": hi,
                "criterion": obj["damage_criterion"],
                "basis": review["basis"],
                "notes": review["notes"],
                "measured": review["measured"],
                "preview": "../../" + obj["preview"],
                "box": preview_box(obj["preview"]),
                "fresh": key in edits,
                **(
                    {"recommended_N": review["recommended_N"]}
                    if "recommended_N" in review
                    else {}
                ),
            }
        )
    if sum(r["fresh"] for r in ranked) != len(edits):
        raise ValueError("初估表中有未进入排序的物体")

    def order(r):
        a, b = Decimal(str(r["low"])), Decimal(str(r["high"]))
        return (a + b) / 2, a, b

    def fmt(v):
        return format(v.normalize(), "f")

    ranked.sort(key=order)
    title = f"{len(ranked)} 件物体损伤力排序"
    lines = [
        "# " + title,
        "",
        f"按区间中点升序，**加粗为可微调的 {len(edits)} 件**，另 {len(ranked) - len(edits)} 件供对照。相同区间合并。中点只用于排序，重叠区间不能确定谁先损伤。",
        "",
        "[逐件查看与微调](damage-ranking.html) · [可编辑初估表](damage_priors.csv) · [仿真判据说明](README.md)",
        "",
        "| 中点 N | 区间 N | 对照物体 | **可微调物体** |",
        "|---:|---:|---|---|",
    ]
    for (mid, lo, hi), items in groupby(ranked, key=order):
        old, new = [], []
        for r in items:
            (new if r["fresh"] else old).append(r["name"])
        extra = "**" + "、".join(new) + "**" if new else "—"
        lines.append(
            f"| {fmt(mid)} | {fmt(lo)}–{fmt(hi)} | {'、'.join(old) or '—'} | {extra} |"
        )
    if pending:
        lines.extend(["", "待定，未参与排序的物体有" + "、".join(pending) + "。"])
    lines.append("")
    (HERE / "damage-ranking.md").write_text("\n".join(lines), encoding="utf-8")
    payload = json.dumps(
        {"items": ranked, "pending": pending, "header": header, "priors": priors},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    page = (HERE / "ranking_template.html").read_text(encoding="utf-8")
    (HERE / "damage-ranking.html").write_text(
        page.replace("/*RANKING*/{}", payload), encoding="utf-8"
    )
