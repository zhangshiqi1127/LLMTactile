"""Command-line harness. Keep calibration, benchmark, release and scale changes separate."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"
import cv2
import numpy as np
from evaluate import evaluate
from export import save_asset
from mesh import load_fit, mesh
from PIL import Image
from registration import calibrate, scene
from shape import fit
from texture import bake


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reconstruct(inputs, root, cfg):
    from capture import map_train, prepare

    work = root / "work"
    if work.exists():
        raise FileExistsError(
            f"Choose a fresh directory to avoid mixing captures: {work}"
        )
    work.mkdir(parents=True)
    files = [inputs / name for name in [cfg["video"], *cfg["photos"]]] + sorted(
        (inputs / "masks").glob("*.png")
    )
    write(work / "hashes.json", {str(p.relative_to(inputs)): digest(p) for p in files})
    write(root / "config.json", cfg)
    prepare(cfg, inputs, work)
    map_train(work)
    calibrate(work, cfg)
    fit(work, cfg)


def benchmark(root, cfg, width):
    work = root / "work"
    cams, _, tip = scene(work)
    params = np.load(work / "fit.npz")
    variants = {}
    coverage = {}
    for k in ("direct", "optimized"):
        data = load_fit(params, k, tip, cfg)
        if k == "optimized" and cfg.get("fixed_shape"):
            if not np.array_equal(data[0].vertices, variants["direct"][0][0].vertices):
                raise ValueError("固定几何在拟合后发生改变")
            tex, filled = variants["direct"][1], coverage["direct"]
        else:
            tex, filled = bake(work, cams, cfg, data, width)
        coverage[k] = filled
        variants[k] = (data, tex)
        save_asset(root / "benchmark" / k, data, tex, cfg, glb_only=True)
    results = evaluate(work, cfg, cams, variants)
    write(root / "benchmark" / "metrics.json", results)
    print("Held-out means", {k: v["mean"] for k, v in results.items()})
    data = variants["optimized"][0]
    if cfg["release_extra_photos"]:
        tex, coverage["release"] = bake(work, cams, cfg, data, width, release=True)
    else:
        tex, coverage["release"] = variants["optimized"][1], coverage["optimized"]
    save_asset(root / "asset", data, tex, cfg)
    if cfg.get("alternative_width_mm"):
        save_asset(root / "by_width", data, tex, cfg, axis="width", glb_only=True)
    write(
        root / "coverage.json",
        {
            "unobserved_body_uv_fraction"
            if "appearance" in cfg or cfg.get("radial_fill")
            else "nearest_filled_body_uv_fraction": coverage,
            "coverage_stage": "before symmetry, colour interpolation and panel overrides"
            if "appearance" in cfg or cfg.get("radial_fill")
            else "classic",
            "panel_frames": cfg.get("panel_frames", []),
            "texture_views": cfg["texture_views"],
            "extra_release_views": cfg["release_extra_photos"],
        },
    )
    return data, tex, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("apple.json")
    )
    parser.add_argument("--texture-width", type=int, default=3072)
    parser.add_argument("--rescale-height-mm", type=float)
    args = parser.parse_args()
    root = args.out.resolve()
    cv2.setNumThreads(3)
    if args.rescale_height_mm is not None:
        cfg = json.loads((root / "config.json").read_text())
        cfg.update(height_mm=args.rescale_height_mm, height_source="CLI override")
        tex = np.array(Image.open(root / "asset" / "skin.png"))
        data = mesh(
            np.load(root / "work" / "fit.npz")["optimized"],
            scene(root / "work")[2],
            stem=cfg["stem"],
        )
        save_asset(root / f"height_{args.rescale_height_mm:g}mm", data, tex, cfg)
        return
    if not args.inputs:
        parser.error("--inputs required for reconstruction")
    cfg = json.loads(args.config.read_text())
    if args.texture_width < 512 or args.texture_width % 2:
        parser.error("Choose an even width >=512")
    reconstruct(args.inputs.resolve(), root, cfg)
    data, tex, results = benchmark(root, cfg, args.texture_width)
    from report import report

    report(root, cfg, data, tex, results)


if __name__ == "__main__":
    main()
