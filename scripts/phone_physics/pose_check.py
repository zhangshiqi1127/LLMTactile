"""Verify the native initial state and export paired first-frame contact sheets."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .assets import digest
from .contact_pose import DIR, asset, observation, residuals
from .contact_render import CROP, body_pose
from .hand_response import records
from .motion import decode, source
from .records import read, write


def verify(o, xyz):
    """Checks apply to all ablations, including shifted trials."""
    for r in o["trials"]:
        c = o["clips"][r["clip"]]
        pose = c["pose"]
        rotation, pos = body_pose(r)
        q = np.array(r["native"]["rotation_wxyz"][0])
        if not np.isclose(abs(q @ pose["wxyz"]), 1, atol=1e-6):
            raise ValueError("仿真初始旋转与估计不符")
        expected = np.array(pose["xyz_m"]) * 1000 + [*r["shift"], 0]
        if not np.allclose(pos[0] * 1000, expected, atol=0.001, rtol=0):
            raise ValueError("回放中心与配准不符")
        height = (xyz @ rotation[0, 2]).min() + pos[0, 2] * 1000
        if abs(height - 200) > 0.001:
            raise ValueError("网格初始底面没有贴合桌面")


def adjacent_check(out, obj, meta, clips):
    """Transport the exact two poses two frames back, without registering again.

    This is a local temporal consistency check. It does not assume the video
    contains an independently measured 6D pose or an unoccluded size target.
    """
    for signal in records(out.parent / obj["directory"], meta):
        ep = signal.ep
        subset = [
            c
            for c in clips
            if c["name"] == obj["name"]
            and c["group"][:2] == [ep.dataset, ep.episode]
            and c["start"] >= 2
        ]
        for cam in ("front", "left"):
            tasks = {c["start"] - 2: c for c in subset if cam in c["views"]}
            if not tasks:
                continue
            path = source(ep, cam)
            if not path or digest(path) != signal.summary["replay_video_sha256"][cam]:
                raise ValueError("复核录像不匹配")
            for k, im in decode(path, max(tasks) + 1):
                if k not in tasks:
                    continue
                pose = tasks[k]["pose"]["views"][cam]
                if k in pose["frames"]:
                    raise ValueError("复核帧曾用于配准")
                found = observation(im, pose["center_px"])
                if not found:
                    continue
                old, new = [
                    np.asarray(pose[key]["hull_px"], np.float32)
                    for key in ("default", "registered")
                ]
                ratio = np.median(np.ptp(new @ DIR.T, axis=0) / found["width"])
                pose["neighbor"] = {
                    "frame": k,
                    "default_iou": residuals(old, found)["iou"],
                    "registered_iou": residuals(new, found)["iou"],
                    "projected_to_observed_span": float(ratio),
                    "center_delta_px": float(
                        np.linalg.norm(found["center"] - pose["center_px"])
                    ),
                }


def sheet(out, data):
    """Display actual video tiles with the two projected object contours."""
    if not all(c.get("pose") for c in data["clips"]):
        return
    for entry in read(out / "runs.json")["runs"]:
        obj = read(out / entry["file"])
        meta = read(out.parent / obj["directory"] / "physics.json")
        xyz, _, _, files = asset(meta)
        if any(files != c["pose"]["asset_sha256"] for c in obj["clips"]):
            raise ValueError("纹理或网格已变化")
        verify(obj, xyz)
        adjacent_check(out, obj, meta, data["clips"])
    face = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
    if not face.exists():
        return
    head = ImageFont.truetype(str(face), 25)
    font = ImageFont.truetype(str(face), 19)
    w, h = data["size"]
    rows = []
    by_name = {}
    for c in data["clips"]:
        by_name.setdefault(c["name"], []).append(c)
    for i, (name, clips) in enumerate(by_name.items(), 1):
        path = f"pose_{i}.jpg"
        canvas = Image.new("RGB", (1380, 126 + len(clips) * 246), "#f3f6f5")
        pen = ImageDraw.Draw(canvas)
        pen.rectangle((0, 0, 1380, 76), fill="#122b38")
        pen.text((28, 18), f"{name}   /   首帧摆放核对", font=head, fill="white")
        pen.text((552, 23), "橙线   默认姿态", font=font, fill="#ffb770")
        pen.text((736, 23), "青线   双视角配准", font=font, fill="#59eed5")
        pen.text(
            (982, 23), "同一相机偏移    ·    含手指遮挡", font=font, fill="#e0eeed"
        )
        for k in range(2):
            for j, subject in enumerate(("真机", "投影轮廓", "仿真")):
                pen.text(
                    (185 + 610 * k + 196 * j, 86),
                    ("正面" if k == 0 else "左侧") + "   /   " + subject,
                    font=font,
                    fill="#253e4e",
                )
        for j, c in enumerate(clips):
            c["sheet"] = path
            y = 122 + j * 246
            pen.text((23, y + 39), f"#{c['start']}", font=head, fill="#152f43")
            pen.text(
                (23, y + 88),
                "留出" if c["part"] == "check" else "拟合",
                font=font,
                fill="#007966",
            )
            for k, cam in enumerate(("front", "left")):
                if cam not in c["views"]:
                    continue
                x = 165 + 610 * k
                view = c["views"][cam]
                video = cv2.VideoCapture(str(out / view["src"]))
                ok, frame = video.read()
                video.release()
                if not ok:
                    raise ValueError("缺少核对帧")
                pose = c["pose"]["views"][cam]
                tile = c["modes"]["governed"]["tile"]
                a, b = divmod(tile, 3)
                sim = frame[a * h : (a + 1) * h, b * w : (b + 1) * w]
                scale = w / CROP[0]

                def crop(image, scale=scale):
                    return cv2.getRectSubPix(
                        image, (192, 192), (w / 2 - 0.5, h / 2 + 30 * scale - 0.5)
                    )

                real = crop(frame[:h, :w])
                overlay = real.copy()
                for key, color in [
                    ("default", (65, 162, 255)),
                    ("registered", (224, 255, 42)),
                ]:
                    uv = (
                        np.array(pose[key]["hull_px"]) - view["center_px"] - [0, 30]
                    ) * scale + 95.5
                    cv2.polylines(
                        overlay,
                        [np.rint(uv).astype("int32")],
                        True,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                for col, img in enumerate((real, overlay, crop(sim))):
                    canvas.paste(Image.fromarray(img[:, :, ::-1]), (x + 196 * col, y))
                a, b = [pose[l]["iou"] for l in ("default", "registered")]
                pen.text(
                    (x + 6, y + 199),
                    f"首帧轮廓重叠度    {a:.1%}  →  {b:.1%}",
                    font=font,
                    fill="#375263",
                )
                rows.append(
                    {
                        "name": name,
                        "start": c["start"],
                        "part": c["part"],
                        "cam": cam,
                        "default_iou": a,
                        "registered_iou": b,
                        "axis_world": c["pose"]["axis_world"],
                        "pose": c["pose"]["wxyz"],
                        "center_m": c["pose"]["xyz_m"],
                        "bias_px": pose["bias_px"],
                        "frames": pose["frames"],
                        "adjacent": pose.get("neighbor"),
                    }
                )
        canvas.save(out / path, quality=94, subsampling=0)
    write(out / "pose_check.json", rows)
