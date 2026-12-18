"""Paired offline video, encoded as tiles in one stream to prevent drift between panels."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .assets import digest
from .contact_render import CROP, SIZE, Renderer, body_pose, camera
from .motion import decode, locate, project, source
from .records import ROOT, read, write
from .visual_tracks import tracks

MODES = ("joint", "delay", "aligned", "anchored", "feedback")
CAMERAS = ("front", "left")


def framing(center, first, cam):
    initial = project(center[None, :], cam)[0][0]
    det = locate(first, initial, None)
    pixel = initial if det is None else det["point"]
    window = np.clip(
        np.rint(pixel - [0, 30]), CROP / 2, np.array([640, 480]) - CROP / 2
    )
    # Same fixed crop scale for the two panels. No future pixels or heights
    # participate in registering their centers.
    offset = pixel - initial
    return window, offset, camera(cam, window - offset)


def make_video(target, frames, rate):
    w, h = SIZE
    tmp = target.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{3 * w}x{2 * h}",
        "-r",
        str(rate),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "10",
        "-threads",
        "5",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for frame in frames:
                enc.stdin.write(frame.tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("无法编码同步画面")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def tiles(renderer, plans, images, center, cam):
    w, h = SIZE
    frame = np.zeros((2 * h, 3 * w, 3), np.uint8)
    for i, img in enumerate(images):
        bgr = cv2.getRectSubPix(img, tuple(CROP), tuple(center - 0.5))
        frame[:h, :w] = cv2.resize(bgr, SIZE, interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        for j, poses in enumerate(plans, 1):
            if poses is None:
                continue
            row, col = divmod(j, 3)
            frame[row * h : (row + 1) * h, col * w : (col + 1) * w] = renderer.frame(
                poses[i], cam
            )
        yield frame


def poses_for(renderer, item, index, c, modes):
    trials = {
        t["kind"]: t
        for t in item["trials"]
        if t["clip"] == index and t["shift"] == [0, 0]
    }
    paths = []
    for mode in modes:
        r = trials.get(mode)
        if r is None:
            paths.append(None)
            continue
        bones = renderer.hand(c.angles[r["drive"]])
        bones[:, 1, :3, :3], bones[:, 1, :3, 3] = body_pose(r)
        paths.append(bones)
    return paths


def render(out):
    out = out.resolve()
    cv2.setNumThreads(1)
    suite = read(out / "runs.json")
    modes = (
        ("base_cmd", "governed", "aligned", "force_pose", "refit_cmd")
        if "drive" in read(out / "calibration.json")
        else MODES
    )
    if "camera_bias_px" in read(out / "calibration.json"):
        modes = ("no_response", "governed", "dynamic", "force_pose", "refit_cmd")
    d = out / "media"
    d.mkdir(exist_ok=True)
    versions = [
        digest(Path(__file__).with_name(name + ".py"))
        for name in ["contact_media", "contact_render", "visual_tracks"]
    ]
    renderer = None
    index = []
    for n, ref in enumerate(suite["runs"], 1):
        item, meta, signals, clips = tracks(out, ref)
        asset = (ROOT / meta["geometry"]["file"]).parent
        textures = [digest(asset / (item["name"] + ".obj")), digest(asset / "skin.png")]
        fingerprint = hashlib.sha256(
            json.dumps(
                [versions, textures, ref["sha256"], digest(out / "calibration.json")]
            ).encode()
        ).hexdigest()
        for s in signals:
            ids = [
                j
                for j, c in enumerate(clips)
                if c.meta["group"][:2] == [s.ep.dataset, s.ep.episode]
            ]
            if not ids:
                continue
            for cam in CAMERAS:
                path = source(s.ep, cam)
                if not path:
                    continue
                if digest(path) != s.summary["replay_video_sha256"][cam]:
                    raise ValueError(f"{cam} 视频已变化")
                needed = {}
                for j in ids:
                    stem = f"{n}_{j}_{cam}"
                    target = d / (stem + ".mp4")
                    label = d / (stem + ".json")
                    if label.exists() and target.exists():
                        record = read(label)
                        if record["fingerprint"] == fingerprint and record[
                            "sha256"
                        ] == digest(target):
                            index.append(record)
                            continue
                    needed[j] = (target, label)
                if not needed:
                    continue
                if renderer is None:
                    renderer = Renderer()
                renderer.asset(meta)
                end = max(clips[j].meta["start"] + len(clips[j].time) for j in needed)
                stream = decode(path, end)
                for j, (target, label) in needed.items():
                    c = clips[j]
                    print(item["name"], cam, c.meta["start"], len(c.time), flush=True)
                    a = c.meta["start"]
                    imgs = []
                    for k, img in stream:
                        if k >= a:
                            imgs.append(img.copy())
                        if k + 1 == a + len(c.time):
                            break
                    if len(imgs) != len(c.time):
                        raise ValueError("同步录像不完整")
                    plans = poses_for(renderer, item, j, c, modes)
                    x, y, r = c.origin
                    if c.pose:
                        # Both panels have one common crop. The optical bias
                        # belongs to the camera, never to this particular clip.
                        offset = np.asarray(c.pose["views"][cam]["bias_px"])
                        uv = project(np.array([c.pose["xyz_m"]]), cam)[0][0] + offset
                        center = np.clip(
                            np.rint(uv - [0, 30]),
                            CROP / 2,
                            np.array([640, 480]) - CROP / 2,
                        )
                        view = camera(cam, center - offset)
                    else:
                        center, offset, view = framing(
                            np.array([x, y, 0.2 + r]), imgs[0], cam
                        )
                    rate = s.summary["rate_hz"]
                    frames = tiles(renderer, plans, imgs, center, view)
                    make_video(target, frames, rate)
                    record = {
                        "name": item["name"],
                        "clip": j,
                        "cam": cam,
                        "src": "media/" + target.name,
                        "offset_px": offset.tolist(),
                        "center_px": center.tolist(),
                        "frames": len(imgs),
                        "rate": rate,
                        "sha256": digest(target),
                        "fingerprint": fingerprint,
                    }
                    write(label, record)
                    index.append(record)
                # Finish the decoder and check its return code.
                if next(stream, None) is not None:
                    raise ValueError("多余相机帧")
    write(d / "manifest.json", {"modes": modes, "size": SIZE, "records": index})
    return index


if __name__ == "__main__":
    render(Path(sys.argv[1]))
