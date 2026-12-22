"""Relative image motion for fixed-camera sliding experiments (not contact-point slip)."""

import subprocess

import cv2
import numpy as np


def unit(axis):
    a = np.asarray(axis, float)
    if a.shape != (2,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-8:
        raise ValueError("请检查滑动方向 axis")
    return a / np.linalg.norm(a)


def video(path, views, size, count, *, preview_width=None):
    """Decode AV1 via system ffmpeg. Keep only the regions needed to review the test."""
    boxes = [v[k] for v in views.values() for k in ("finger_box", "object_box")]
    boxes.extend(b for v in views.values() for b in v.get("support_boxes", []))
    w, h = size
    if not boxes or not all(
        0 <= x < a <= w and 0 <= y < b <= h for x, y, a, b in boxes
    ):
        raise ValueError("请检查 finger_box 和 object_box 的范围")
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        check=False,
    )
    if probe.stdout.strip() != f"{w},{h}".encode():
        raise ValueError(f"视频尺寸与标注不一致 {path}")
    x, y = np.maximum(0, np.min(boxes, 0)[:2] - 36) // 2 * 2
    a, b = np.minimum(size, np.max(boxes, 0)[2:] + 36) // 2 * 2
    filters = f"crop={a - x}:{b - y}:{x}:{y}"
    width, height = a - x, b - y
    if preview_width and width > preview_width:
        height = max(2, round(height * preview_width / width / 2) * 2)
        width = preview_width
        filters += f",scale={width}:{height}:flags=area"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode or len(proc.stdout) != count * height * width * 3:
        raise ValueError(f"视频解码或帧数异常 {path} {proc.stderr[:160]!r}")
    return np.frombuffer(proc.stdout, np.uint8).reshape(
        count, height, width, 3
    ), np.array([x, y, x, y])


def flow(images, rects, reused):
    """Forward-backward checked KLT over a two-frame baseline, sampled on the center frame."""
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    points = []
    tags = []
    for k, (x, y, m, n) in enumerate(rects):
        v = np.array(np.mgrid[x:m:3, y:n:3]).reshape(2, -1).T.astype("float32")
        points.extend(v)
        tags.extend([k] * len(v))
    p = np.array(points)
    tags = np.array(tags)
    out = np.full((len(gray), len(rects), 3), np.nan)
    opt = {"winSize": (11, 11), "maxLevel": 2, "minEigThreshold": 0.0001}
    for i in range(1, len(gray) - 1):
        if reused[i - 1 : i + 2].any():
            continue
        a, b = gray[i - 1], gray[i + 1]
        q, s, e = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opt)
        back, t, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opt)
        keep = (
            (s[:, 0] > 0)
            & (t[:, 0] > 0)
            & (np.linalg.norm(back - p, axis=1) < 0.65)
            & (e[:, 0] < 10)
            & (np.linalg.norm(q - p, axis=1) < 18)
        )
        for j in range(len(rects)):
            v = (q - p)[keep & (tags == j)]
            if len(v) >= 5:
                m = np.median(v, 0)
                out[i, j] = [*m, np.median(np.linalg.norm(v - m, axis=1))]
    return out


def projected(f, g, axis):
    delta = g[:, :2] - f[:, :2]
    vel = delta @ unit(axis)
    vel[
        (f[:, 2] > 0.85)
        | (g[:, 2] > 1.6)
        | (abs(vel) < 0.65 * np.linalg.norm(delta, axis=1))
    ] = np.nan
    return vel


def consensus(v):
    """At least two patches must move in the same direction, with a strict majority."""
    count = np.sum(np.isfinite(v), axis=1)
    a = np.ma.median(np.ma.masked_invalid(v), axis=1).filled(np.nan)
    agree = (v * np.sign(a[:, None]) >= 0.2).sum(1)
    a[(agree < 2) | (2 * agree <= count)] = np.nan
    return a


def motion(images, origin, views, reused, primary=None):
    rects = []
    offsets = {}
    for name, v in views.items():
        boxes = [v["finger_box"], v["object_box"], *v.get("support_boxes", [])]
        offsets[name] = slice(len(rects), len(rects) + len(boxes))
        rects.extend(np.asarray(boxes) - origin)
    tracks = flow(images, rects, reused)
    result = {}
    for name, v in views.items():
        f, *others = tracks[:, offsets[name]].transpose(1, 0, 2)
        speeds = np.column_stack([projected(f, g, v["axis"]) for g in others])
        if primary is not None:
            primary[name] = speeds[:, 0]
        result[name] = speeds[:, 0] if len(others) == 1 else consensus(speeds)
    return result
