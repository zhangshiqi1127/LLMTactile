"""Offline stereo evidence for vertical pinch replay. No hardware access."""

import subprocess
from xml.etree import ElementTree

import cv2
import numpy as np
from risk_mvp.real.arm_fk_audit import ARM_JOINTS
from risk_mvp.real.hand_kinematics import HAND_JOINTS
from scipy.spatial.transform import Rotation
from ur7e_xhand_sim.cameras import load_camera_views

from .compliance import LAYOUT
from .records import read


def transforms(q, link, parents):
    chain = []
    while link != "base_link":
        j = parents[link]
        chain.append(j)
        link = j.find("parent").get("link")
    R = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    pos = np.tile([0.0, 0.0, 0.2], (len(q), 1))
    for joint in reversed(chain):
        origin = joint.find("origin")
        if origin is not None:
            pos += R @ np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            R = (
                R
                @ Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            )
        if joint.get("type") != "fixed":
            col = (ARM_JOINTS + HAND_JOINTS).index(joint.get("name"))
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            R = R @ Rotation.from_rotvec(q[:, col, None] * axis).as_matrix()
    return R, pos


def fingers(ep):
    """Interpolate the UR joints to hand samples, in the repository camera frame."""
    parents = {
        j.find("child").get("link"): j
        for j in ElementTree.parse(LAYOUT.with_name("ur7e_xhand.urdf")).findall("joint")
    }
    lag = ep.hand_lag_s if ep.hand_lag_s is not None else np.zeros_like(ep.t)
    if np.max(abs(lag)) > 0.1 or np.any(np.diff(ep.t + lag) <= 0):
        raise ValueError("手臂与手指采样不同步")
    arm = np.array([np.interp(ep.t + lag, ep.t, c) for c in ep.arm.T]).T
    q = np.c_[arm, ep.joints]
    return [
        (transforms(q, f["link_name"], parents), np.array(f["positions_link_m"]))
        for f in read(LAYOUT)[:3]
    ]


def lift_paths(ep, summary):
    if any(x is None for x in (ep.joints, ep.arm, ep.pressure)):
        return []
    tips = fingers(ep)
    found = []
    grips = [a for a in summary["actions"] if a["kind"] == "grasp"]
    rate = summary["rate_hz"]
    for j, event in enumerate(grips):
        a = event["frame_start"]
        b = event["frame_end"] + 1
        if b - a < 10:
            continue
        next_bout = next(
            (
                e["frame_start"]
                for e in summary["actions"]
                if e["frame_start"] >= b and e["bout"] != event["bout"]
            ),
            len(ep.t),
        )
        end = min(
            len(ep.t),
            b + round(4 * rate),
            grips[j + 1]["frame_start"] if j + 1 < len(grips) else len(ep.t),
            next_bout,
        )
        sl = slice(a, end)
        if np.max(np.diff(ep.t[sl])) > 2.5 / rate:
            continue
        fz = ep.touch[sl, :, 2].clip(0)
        other = 1 + int(np.argmax(fz[: b - a, 1:3].sum(0)))
        pair = [0, other]
        pair_z = fz[:, pair]
        if (pair_z[: b - a].min(1) >= 0.2).sum() < 6:
            continue
        points = []
        for k in pair:
            (R, p), surface = tips[k]
            w = ep.pressure[a:b, k]
            valid = (w.sum(1) > 1) & ~ep.saturated[a:b, k]
            if not valid.any():
                break
            w = w[valid]
            center = np.median((w @ surface) / w.sum(1, keepdims=True), axis=0)
            points.append(R[sl] @ center + p[sl])
        if len(points) != 2:
            continue
        pos = np.mean(points, axis=0)
        z = (pos[:, 2] - pos[0, 2]) * 1000
        if np.percentile(z[: b - a], 90) < 12:
            continue
        lag = ep.hand_lag_s[sl] if ep.hand_lag_s is not None else 0
        gap = np.linalg.norm(points[0] - points[1], axis=1) * 1000
        found.append(
            {
                "event": event,
                "a": a,
                "end": end,
                "b": b,
                "pair": pair,
                "xyz": pos,
                "gap": gap,
                "z": z,
                "forces": pair_z,
                "others": fz.sum(1) - pair_z.sum(1),
                "sat": ep.saturated[sl][:, pair].any(1),
                "time": ep.t[sl] + lag,
            }
        )
    return found


def project(xyz, cam):
    v = load_camera_views()[0]["scene_" + cam]
    rotation = Rotation.from_quat(v["optical_quaternion_xyzw"]).as_matrix()
    matrix = rotation @ np.array(v["intrinsics"]).T
    x = (xyz - np.array(v["position_m"])) @ matrix
    uv = x[:, :2] / x[:, 2:]
    dz = (matrix[2, :2] - uv * matrix[2, 2]) / x[:, 2:] * 0.001
    return uv, dz


def source(ep, cam):
    root = ep.path.parents[2]
    info = read(root / "meta/info.json")
    key = "observation.images.cam_" + cam
    if (
        key not in info["features"]
        or not info.get("video_path")
        or info["features"][key]["shape"] != [480, 640, 3]
    ):
        return None
    path = root / info["video_path"].format(
        episode_index=ep.episode - 1,
        episode_chunk=(ep.episode - 1) // info["chunks_size"],
        video_key=key,
    )
    return (
        path
        if path.is_file() and path.resolve().is_relative_to(root.resolve())
        else None
    )


def decode(path, n):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        str(path),
        "-frames:v",
        str(n),
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in range(n):
            data = proc.stdout.read(480 * 640 * 3)
            if len(data) != 480 * 640 * 3:
                break
            yield i, np.frombuffer(data, np.uint8).reshape(480, 640, 3)
        if proc.wait(timeout=15) or i + 1 != n or len(data) != 480 * 640 * 3:
            raise ValueError("相机帧数与状态记录不符")


def locate(image, center, ref):
    """Select a compact coloured object near the projected fingers, independent of force."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Suppress the mostly neutral hand and table. Do not infer motion from those pixels.
    mask = cv2.inRange(hsv, (0, 52, 38), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    options = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 150:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if (
            w < 9
            or h < 9
            or max(w, h) > 205
            or min(x, y) < 1
            or x + w >= image.shape[1] - 1
            or y + h >= image.shape[0] - 1
        ):
            continue
        pos = np.array([x + 0.5 * w, y + 0.5 * h])
        local = np.zeros((h, w), np.uint8)
        cv2.drawContours(local, [c], -1, 255, -1, offset=(-x, -y))
        hist = cv2.calcHist(
            [hsv[y : y + h, x : x + w]], [0], local, [18], [0, 180]
        ).ravel()
        hist = np.sqrt(hist / hist.sum())
        dist = np.linalg.norm(pos - center)
        score = dist - 13 * np.log(area)
        if ref is None:
            if dist > 73:
                continue
        else:
            overlap = hist @ ref["hist"]
            if overlap < 0.58 or not 0.42 < area / ref["area"] < 2 or dist > 104:
                continue
            score += 30 * abs(np.log(area / ref["area"])) - 50 * overlap
        options.append(
            (score, {"box": [x, y, w, h], "hist": hist, "area": area, "point": pos})
        )
    return min(options, key=lambda x: x[0])[1] if options else None


def track(crops, uv, dz, z):
    ref = None
    pixels = np.full((len(z), 2), np.nan)
    boxes = []
    for i, im in enumerate(crops):
        detection = locate(im, uv[i], ref)
        if not detection:
            boxes.append(None)
            continue
        if ref is None:
            ref = detection
        pixels[i] = detection["point"]
        boxes.append(detection["box"])
    delta = pixels - uv
    if np.isfinite(delta[:5, 1]).sum() < 3:
        return None
    delta -= np.nanmedian(delta[:5], axis=0)
    measured = z + delta[:, 1] / dz[:, 1]
    horizontal = delta[:, 0] - dz[:, 0] * (measured - z)
    measured[abs(horizontal) > 15] = np.nan
    return {"y": measured, "boxes": boxes, "err": horizontal}


def observe(d):
    tracks = []
    for v in d["views"].values():
        tracks.append(
            track(v["crops"], v["uv"], v["dz"], d["z"]) if v.get("crops") else None
        )
    # Tall, upright objects often lose their lower contour behind a finger.
    # Select a common landmark from agreement alone, never from replay loss.
    if all(tracks):
        top = []
        for r, v in zip(tracks, d["views"].values(), strict=True):
            boxes = np.array([x or [np.nan] * 4 for x in r["boxes"]])
            w, h = np.nanmedian(boxes[:5, 2:], axis=0)
            if h < 60 or h < 1.25 * w:
                return tracks
            top.append(r["y"] - 0.5 * (boxes[:, 3] - h) / v["dz"][:, 1])
        if np.isfinite(top[0] - top[1]).any() and np.nanmedian(
            abs(top[0] - top[1])
        ) < 0.7 * np.nanmedian(abs(tracks[0]["y"] - tracks[1]["y"])):
            for r, y in zip(tracks, top, strict=True):
                r.update(y=y, landmark="top")
    return tracks


def review_frames(d, tracks):
    """Paired crops from the same record index. Boxes display tracker input quality."""
    import base64

    result = []
    for i in range(len(d["time"])):
        views = []
        for v, r in zip(d["views"].values(), tracks):
            im = (
                v["crops"][i].copy()
                if v.get("crops")
                else np.zeros((300, 240, 3), np.uint8)
            )
            if r and r["boxes"][i]:
                x, y, w, h = r["boxes"][i]
                color = (130, 250, 70) if np.isfinite(r["y"][i]) else (90, 115, 245)
                cv2.rectangle(im, (x, y), (x + w, y + h), color, 1)
            if "uv" in v:
                cv2.drawMarker(
                    im,
                    tuple(v["uv"][i].round().astype(int)),
                    (255, 225, 30),
                    cv2.MARKER_CROSS,
                    12,
                    2,
                )
            views.append(im)
        thumb = cv2.resize(np.hstack(views), (352, 220), interpolation=cv2.INTER_AREA)
        result.append(
            base64.b64encode(
                cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
            ).decode()
        )
    return result


def capture(ep, summary):
    from .assets import digest

    notes = summary["motion_log"] = []
    try:
        ds = lift_paths(ep, summary)
    except ValueError as exc:
        notes.append(str(exc))
        return []
    if not ds:
        return []
    cv2.setNumThreads(1)
    for d in ds:
        d["views"] = {}
    for cam in ["front", "left"]:
        try:
            path = source(ep, cam)
            if path is None:
                raise ValueError("缺少匹配标定的 640×480 视频")
            summary.setdefault("replay_video_sha256", {})[cam] = digest(path)
            for d in ds:
                uv, dz = project(d["xyz"], cam)
                if not np.all(np.isfinite(uv)) or np.min(abs(dz[:, 1])) < 0.1:
                    raise ValueError("相机投影退化")
                offset = uv[0].round().astype(int) - [120, 150]
                d["views"][cam] = {
                    "uv": uv - offset,
                    "dz": dz,
                    "crops": [],
                    "offset": offset,
                }
            for i, im in decode(path, max(d["end"] for d in ds)):
                for d in ds:
                    if d["a"] <= i < d["end"]:
                        v = d["views"][cam]
                        x, y = v["offset"]
                        v["crops"].append(
                            cv2.getRectSubPix(
                                im, (240, 300), (float(x) + 119.5, float(y) + 149.5)
                            )
                        )
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            for d in ds:
                d["views"][cam] = {}
            notes.append(f"{cam} 跟踪跳过，{exc}")
    return ds
