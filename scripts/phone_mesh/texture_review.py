"""Build a synchronized offline comparison with optional labelled recalibration."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np


def read(p):
    return json.loads(p.read_text())


def compare(old, new, yaw, pitch, revisions=False):
    changes = []
    cfg = read(new / "config.json")
    previous = read(old / "config.json")
    name = cfg["asset_name"]
    if any(cfg[k] != previous[k] for k in ("asset_name", "holdout")):
        raise ValueError("对比需要同一物体及相同的检查帧")
    for filename in ("fit.npz", "scene.npz"):
        with (
            np.load(old / "work" / filename) as a,
            np.load(new / "work" / filename) as b,
        ):
            # Part labels only guide texture fusion. Still compare every vertex,
            # triangle, UV coordinate, and camera parameter exactly.
            ignore = {"part_id"} if filename == "fit.npz" else set()
            keys = set(a.files) - ignore
            if keys != set(b.files) - ignore or not all(
                np.array_equal(a[k], b[k]) for k in keys
            ):
                if not revisions:
                    raise ValueError(f"{name} 的几何、UV 或相机已变化，请单独检查")
                changes.append("网格或 UV" if filename == "fit.npz" else "相机")
    if read(old / "work/hashes.json") != read(new / "work/hashes.json"):
        raise ValueError("对比需要同一批素材")
    info = read(new / "asset/info.json")
    if not np.allclose(
        info["xyz_mm"], read(old / "asset/info.json")["xyz_mm"], rtol=0, atol=1e-6
    ):
        raise ValueError("模型定标不同")
    scores = [read(p / "benchmark/metrics.json")["optimized"] for p in (old, new)]
    obj = {
        "name": name,
        "versions": [old.name, new.name],
        "changes": changes,
        "labels": ["通用贴图", "分层贴图"]
        if previous.get("appearance") == {}
        and set(cfg.get("appearance", {})) & {"shell", "sheet"}
        else ["原版", "新版"],
        "start": [float(yaw), float(pitch)],
        "radius": max(info["xyz_mm"]) * 0.00052,
        "note": cfg.get("guide_notes", ""),
        "checks": len(cfg["holdout"]),
        "scores": scores,
    }
    assets = [
        base64.b64encode((p / "asset" / (name + ".glb")).read_bytes()).decode()
        for p in (old, new)
    ]
    print(name, *[round(m["mean"]["texture_ncc"] or 0, 4) for m in scores])
    return obj, assets


def frames(old, new, scores, yaw):
    """Crop all versions identically. Keep the optional yaw diagnostic separate."""
    work = new / "work"
    result = []
    if yaw:
        from check_yaw import rotate
        from evaluate import view
        from mesh import load_fit
        from registration import scene

        cfg = read(new / "config.json")
        data = load_fit(np.load(work / "fit.npz"), "optimized", None, cfg)
        tex = cv2.imread(str(new / "asset/skin.png"))[:, :, ::-1].copy()
        cams = scene(work)[0]
    for key in read(new / "config.json")["holdout"]:
        ref = cv2.imread(str(work / f"rgb/{key}.png"))
        mask = cv2.imread(str(work / f"masks/{key}.png"), 0)
        if not np.array_equal(
            mask, cv2.imread(str(old / "work" / f"masks/{key}.png"), 0)
        ):
            raise ValueError(f"{key} 的检查轮廓已改变")
        x, y, w, h = cv2.boundingRect(mask)
        pad = int(0.075 * max(h, w))
        crop = np.s_[max(y - pad, 0) : y + h + pad, max(x - pad, 0) : x + w + pad]
        imgs = [ref] + [
            cv2.imread(str(root / "work" / f"{key}_optimized.png"))
            for root in [old, new]
        ]
        ncc = [m[key]["texture_ncc"] for m in scores]
        delta = yaw.get(key, {}).get("offset_deg", 0)
        if delta:
            alt, _ = view(data, tex, rotate(cams[key], delta), mask.shape)
            imgs.append(alt[:, :, ::-1])
            ncc.append(yaw[key]["diagnostic"]["texture_ncc"])
        strip = np.hstack([im[crop] for im in imgs])
        encoded = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        result.append(
            {
                "key": key,
                "jpeg": base64.b64encode(encoded).decode(),
                "angle": delta,
                "ncc": ncc,
            }
        )
    return result


def publish(out, items, diagnose_yaw=False, revisions=False):
    panels = []
    reports = {}
    meta = []
    blobs = []
    for old, new, az, el in items:
        info, pair = compare(Path(old), Path(new), az, el, revisions)
        folder = Path(new)
        if diagnose_yaw and read(folder / "config.json").get("appearance", {}).get(
            "wrap"
        ):
            from check_yaw import check

            reports[folder.name] = check(folder)
        panels.append(
            frames(Path(old), folder, info["scores"], reports.get(folder.name, {}))
        )
        meta.append(info)
        blobs.append(pair)
    out.mkdir(exist_ok=True, parents=True)
    (out / "texture_review.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    if reports:
        (out / "yaw.json").write_text(
            json.dumps(reports, indent=2, allow_nan=False) + "\n"
        )
    template = Path(__file__).with_name("texture_review.html").read_text()
    html = template.replace(
        "__MESH_RENDERER__", Path(__file__).with_name("renderer.js").read_text()
    )
    html = html.replace(
        "__DATA__", json.dumps(meta, allow_nan=False).replace("<", "\\u003c")
    ).replace("__MODELS__", json.dumps(blobs))
    html = html.replace(
        "__FRAMES__", json.dumps(panels, allow_nan=False).replace("<", "\\u003c")
    )
    (out / "textures.html").write_text(html)
    index = out / "index.html"
    if index.is_file() and "<!-- texture-review -->" in index.read_text():
        index.write_text(
            index.read_text().replace(
                "<!-- texture-review -->",
                '<a href="textures.html">同角度贴图对比 ↗</a>',
            )
        )
    print((out / "textures.html").resolve().as_uri())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--item",
        nargs=4,
        metavar=("BEFORE", "AFTER", "YAW", "PITCH"),
        action="append",
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--diagnose-yaw",
        action="store_true",
        help="额外检查圆筒训练帧的角度偏差，不修改原相机",
    )
    parser.add_argument(
        "--revisions", action="store_true", help="允许重新拟合网格和相机，逐项标出差异"
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    publish(args.out, args.item, args.diagnose_yaw, args.revisions)
