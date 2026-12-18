"""Diagnose yaw ambiguity of printed round bodies without modifying the model or poses."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from evaluate import metrics, view
from mesh import load_fit
from PIL import Image
from registration import Camera, scene
from scipy.spatial.transform import Rotation


def rotate(cam, angle):
    r = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    return Camera(cam.name, cam.K, cam.R @ r.T, r @ cam.C)


def observe(work, key):
    rgb = cv2.imread(str(work / f"rgb/{key}.png"))[:, :, ::-1].copy()
    mask = cv2.imread(str(work / f"masks/{key}.png"), 0) > 127
    return rgb, mask


def estimate(data, tex, cam, work):
    rgb, mask = observe(work, cam.name)
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    # Score a small interior crop. The angle is the only variable.
    stride = max(1, round(max(h, w) / 320))
    sl = np.s_[y : y + h : stride, x : x + w : stride]
    intrinsic = cam.K.copy()
    intrinsic[:2, 2] -= [x + (1 - stride) / 2, y + (1 - stride) / 2]
    intrinsic[:2] /= stride
    tiny = Camera(cam.name, intrinsic, cam.R, cam.C)
    observed = mask[sl].copy()
    image = rgb[sl].copy()

    def score(a):
        color, pred = view(data, tex, rotate(tiny, a), observed.shape)
        s = metrics(image, observed, color, pred)
        return s["texture_ncc"] if s["texture_ncc"] is not None else -1

    best = max(range(-72, 73, 3), key=score)
    angle = max(np.arange(best - 3, best + 3.01, 0.5), key=score)
    return {"offset_deg": float(angle), "start": score(0), "peak": score(angle)}


def check(folder):
    work = folder / "work"
    cfg = json.loads((folder / "config.json").read_text())
    guide = json.loads((folder / "reconstruction.json").read_text())
    if not cfg.get("appearance", {}).get("wrap") or guide.get("axis", "z") != "z":
        raise ValueError("仅检查竖直圆筒上的图案")
    data = load_fit(np.load(work / "fit.npz"), "optimized", None, cfg)
    tex = np.asarray(Image.open(folder / "asset/skin.png"))
    cams = scene(work)[0]
    cal = json.loads((work / "calibration.json").read_text())
    records = {}
    for key, pair in cal["interpolation"].items():
        if not set(pair) <= set(cal["training_names"]) or set(pair) & set(
            cfg["holdout"]
        ):
            raise ValueError("角度搜索只能用训练帧")
        if abs(cams[pair[0]].C[2]) > 0.82 * np.linalg.norm(cams[pair[0]].C):
            continue
        estimates = [estimate(data, tex, cams[k], work) for k in pair]
        a, b = [v["offset_deg"] for v in estimates]
        # Freeze the estimate before reading the check frame.
        accept = (
            abs(a - b) <= 4
            and min(v["peak"] for v in estimates) > 0.20
            and min(v["peak"] - v["start"] for v in estimates) > 0.10
        )
        offset = (a + b) / 2 if accept else 0.0
        rgb, mask = observe(work, key)
        changed = rotate(cams[key], offset)
        before, after = [
            metrics(rgb, mask, *view(data, tex, c, mask.shape))
            for c in [cams[key], changed]
        ]
        records[key] = {
            "training": dict(zip(pair, estimates)),
            "offset_deg": offset,
            "fixed": before,
            "diagnostic": after,
        }
        print(
            folder.name,
            key,
            offset,
            round(before["texture_ncc"], 3),
            round(after["texture_ncc"], 3),
            flush=True,
        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(2)
    report = {f.name: check(f) for f in args.folders}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
