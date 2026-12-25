"""Run multiple local captures with bounded concurrency and publish an offline index."""

import argparse
import html
import json
import os
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from auto import ROOT, reserve


def read(path):
    return json.loads(path.read_text())


def inspect(folder):
    cfg = read(folder / "config.json")
    name = cfg["asset_name"]
    with zipfile.ZipFile(folder / (name + ".zip")) as z:
        if z.testzip():
            raise ValueError(f"{name} 打包校验失败")
    info = read(folder / "asset/info.json")
    quality = read(folder / "quality.json")
    results = read(folder / "benchmark/metrics.json")
    return {
        "id": folder.name,
        "name": name,
        "method": quality["geometry"],
        "dimensions": info["dimensions"],
        "mesh": info["geometry"],
        "texture": info["texture_px"],
        "material": info.get("material", {}),
        "tinted": bool(
            {"tint_rgb", "transparent_profile"} & cfg.get("appearance", {}).keys()
        ),
        "measurement_deltas_mm": info.get("measurement_deltas_mm", {}),
        "holdout_count": len(quality["held_out_frames"]),
        "initial": results["direct"]["mean"],
        "fitted": results["optimized"]["mean"],
        "fill": quality.get("uv_unobserved", quality.get("uv_nearest_fill")),
        "texture_method": quality.get("texture_method", "classic"),
        "notes": cfg.get("guide_notes", ""),
        "warnings": quality["warnings"],
    }


def publish(out, folders, failed):
    rows = []
    cards = []
    for i, folder in enumerate(folders, 1):
        rec = inspect(folder)
        rows.append(rec)
        name = rec["name"]
        prefix = quote(os.path.relpath(folder, out))

        def link(rel, label, base=prefix):
            return f'<a href="{base}/{quote(rel)}">{label}</a>'

        dims = rec["dimensions"]
        size = " × ".join(
            f"{dims[k + '_mm']:.1f}" for k in ("width", "depth", "height")
        )
        opt = rec["fitted"]
        ncc = opt["texture_ncc"]
        score = "—" if ncc is None else f"{ncc:.2f}"
        coverage = "—" if rec["tinted"] else f"{rec['fill']:.1%}"
        warn = rec["fill"] > 0.05 or ncc is None or ncc < 0.35 or opt["iou"] < 0.90
        badge = "关注纹理" if warn else "已回读"
        if opt["iou"] < 0.90:
            badge = "关注轮廓"
        if rec["tinted"]:
            badge, score, warn = "近似材质", "—", True
        if any(
            abs(v) > 0.05 * (dims[k + "_mm"] - v)
            for k, v in rec["measurement_deltas_mm"].items()
        ):
            badge, warn = "复核尺寸", True
        kind = (
            "辅助拟合"
            if rec["method"] == "guided"
            else "自动轮廓拟合"
            if rec["method"] == "outline"
            else html.escape(rec["method"])
        )
        cover = f'<img alt="{html.escape(name)} 六面渲染" src="{prefix}/preview.jpg">'
        actions = [
            link("viewer.html", "交互预览 ↗"),
            link("photos.jpg", "照片") if (folder / "photos.jpg").exists() else "",
            link("comparison.jpg", "视频帧"),
            link("work/masks.jpg", "分割"),
            link("asset/" + name + ".glb", "GLB"),
            link(name + ".zip", "整包"),
        ]
        cards.append(f"""<article>{link("viewer.html", cover)}<section>
         <div class="line"><small>{i:02}　/　{kind}</small><span class="{"warn" if warn else "ok"}">{badge}</span></div>
         <h2>{html.escape(name)}</h2><div class="dim">{size} mm　·　{rec["mesh"]["triangles"]:,} 面</div>
         <div class="stats"><div>轮廓 IoU<b>{rec["initial"]["iou"]:.1%} → {opt["iou"]:.1%}</b></div><div>纹理 NCC<b>{score}</b></div><div>UV 补色<b>{coverage}</b></div></div>
         <p>{html.escape(rec["notes"])}</p><nav>{" ".join(actions)}</nav>
         <details><summary>检查记录</summary>{html.escape(" ".join(rec["warnings"]) or "无额外警告")}</details></section></article>""")
    manifest = {"results": rows, "failed": failed}
    (out / "summary.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    with zipfile.ZipFile(
        out / "assets.zip", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as bundle:
        bundle.write(out / "summary.json", "summary.json")
        for folder in folders:
            for p in [
                *sorted((folder / "asset").iterdir()),
                folder / "quality.json",
                folder / "preview.jpg",
                folder / "benchmark/metrics.json",
                folder / "reconstruction.json",
                folder / "object.json",
            ]:
                if p.is_file():
                    bundle.write(p, folder.name + "/" + p.name)
    with zipfile.ZipFile(out / "assets.zip") as z:
        if z.testzip():
            raise OSError("批量模型压缩包校验失败")
    template = Path(__file__).with_name("batch.html").read_text()
    failure_text = "未完成　" + "、".join(map(html.escape, failed)) if failed else ""
    (out / "index.html").write_text(
        template.replace("__COUNT__", str(len(rows)))
        .replace("__FAIL__", failure_text)
        .replace("__CARDS__", "".join(cards))
    )
    print((out / "index.html").as_uri())


def main():
    parser = argparse.ArgumentParser(
        prog="./reconstruct --batch", description="并行重建并汇总到一个离线网页"
    )
    parser.add_argument(
        "items", nargs="+", help="物体目录名，或搭配 --collect 指定已有版本目录"
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--collect", action="store_true", help="汇总已验证的输出目录，不重建"
    )
    parser.add_argument("--texture-width", type=int, default=3072)
    parser.add_argument(
        "--texture-mode", choices=["auto", "classic", "surface"], default="auto"
    )
    parser.add_argument("--out", type=Path, help="新的汇总目录")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs 至少为 1")
    if len(set(args.items)) != len(args.items):
        parser.error("请去掉重复目录")
    out = reserve("batch", args.out)
    print("汇总目录", out, flush=True)

    def run(pair):
        i, item = pair
        if args.collect:
            return Path(item).resolve()
        proc = subprocess.run(
            [
                str(ROOT / "reconstruct"),
                item,
                "--texture-width",
                str(args.texture_width),
                "--texture-mode",
                args.texture_mode,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        log = out / f"{i:02}.log"
        log.write_text(proc.stdout)
        if proc.returncode:
            print("未完成", item, log, flush=True)
            return None
        folder = Path(proc.stdout.strip().splitlines()[-1]).parent
        print("完成", folder.name, flush=True)
        return folder

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, enumerate(args.items, 1)))
    failed = [name for name, folder in zip(args.items, runs) if folder is None]
    folders = [f for f in runs if f is not None]
    if len({p.name for p in folders}) != len(folders):
        parser.error("汇总目录名冲突")
    publish(out, folders, failed)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
