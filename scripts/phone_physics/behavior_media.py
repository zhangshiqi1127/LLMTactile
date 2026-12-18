"""Rebuild synchronized real / fixed prior / preselected simulation triptychs."""

from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .records import RESULTS, read, write
from .assets import digest
from .motion import source, decode, project
from .contact_fit import segments
from .contact_render import CROP, SIZE, Renderer, camera
from .hand_response import records
from .behavior_model import command
from .behavior_data import ledger


def encode(file, stream, fps):
    temp = file.with_suffix(".tmp.mp4")
    w, h = SIZE
    args = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{3*w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-crf",
        "16",
        "-g",
        "10",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
            for frame in stream:
                enc.stdin.write(frame.tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("回放视频写入失败")
        temp.replace(file)
    finally:
        temp.unlink(missing_ok=True)


def frames(renderer, images, cam, clip, bones):
    bias = clip["pose"]["views"][cam]["bias_px"]
    initial = project(np.array([clip["pose"]["xyz_m"]]), cam)[0][0] + bias
    center = np.clip(np.rint(initial - [0, 30]), CROP / 2, [640, 480] - CROP / 2)
    view = camera(cam, center - bias)
    paths = []
    for k in ("prior", "robust"):
        trace = clip["results"][k]
        transforms = bones.copy()
        transforms[:, 1, :3, :3] = Rotation.from_quat(
            np.roll(trace["wxyz"], -1, axis=1)
        ).as_matrix()
        transforms[:, 1, :3, 3] = trace["xyz_m"]
        paths.append(transforms)
    for i, img in enumerate(images):
        a = cv2.getRectSubPix(img, tuple(CROP), tuple(center - 0.5))
        real = cv2.resize(a, SIZE, interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        yield np.hstack([real] + [renderer.frame(q[i], view) for q in paths])


def render_object(out, p, folder, model, renderer):
    file = out / "objects" / (p["name"] + ".json")
    item = read(file)
    renderer.asset(p)
    replay = read(folder / "replay.json")
    ledger(p, replay)
    entries = []
    for s in records(folder, p):
        clips = [
            c
            for c in segments(s, replay, model, p["geometry"])
            if c.meta["part"] == "check"
        ]
        if not clips:
            continue
        for cam in ("front", "left"):
            src = source(s.ep, cam)
            if digest(src) != s.summary["replay_video_sha256"][cam]:
                raise ValueError("视频有变更")
            # Use a single stream for all three panels. No per-panel alignment.
            stop = max(c.meta["start"] + len(c.time) for c in clips)
            stream = decode(src, stop)
            for c in clips:
                start = c.meta["start"]
                idx, clip = next(
                    (i, x)
                    for i, x in enumerate(item["clips"])
                    if x["start"] == start and x["group"] == c.meta["group"]
                )
                if not np.allclose(clip["time"], c.time):
                    raise ValueError("轨迹时间不一致")
                c.pose = clip["pose"]
                command(c, dict(p["prior"], mass_kg=p["measured_mass_kg"]), model)
                bones = renderer.hand(c.angles["governed"])
                imgs = []
                for k, img in stream:
                    if k >= start:
                        imgs.append(img)
                    if k + 1 == start + len(c.time):
                        break
                if len(imgs) != len(c.time):
                    raise ValueError("源相机记录截断")
                target = out / "media" / f"{p['name']}_{idx}_{cam}.mp4"
                fps = s.summary["rate_hz"]
                encode(target, frames(renderer, imgs, cam, clip, bones), fps)
                entries.append(
                    dict(
                        name=p["name"],
                        clip=idx,
                        cam=cam,
                        path=target.relative_to(out).as_posix(),
                        fps=fps,
                        count=len(imgs),
                        sha256=digest(target),
                        source=digest(file),
                    )
                )
            for _ in stream:
                pass
    return entries


def videos(out):
    cv2.setNumThreads(1)
    (out / "media").mkdir(exist_ok=True)
    model = read(out / "calibration.json")
    renderer = Renderer()
    items = []
    for r in read(out / "summary.json")["objects"]:
        if r["skip"]:
            continue
        print("真机对比", r["name"], flush=True)
        folder = RESULTS / r["directory"]
        if (
            digest(out / "objects" / (r["name"] + ".json")) != r["sha256"]
            or digest(folder / "physics.json") != r["source"]
        ):
            raise ValueError("物体参数或回放结果已变更")
        items.extend(
            render_object(out, read(folder / "physics.json"), folder, model, renderer)
        )
        write(out / "media.json", items)


if __name__ == "__main__":
    videos(Path(sys.argv[1]))
