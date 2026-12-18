"""Initial object pose, independent of subsequent motion and material trials.

The two calibrated views constrain *shape*, not the visual hull of the hand.
Keep a constant optical offset across trials. Partial outlines are useful as
lower bounds. Hue breaks some of the upright / inverted symmetries.
"""

from functools import lru_cache

import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .assets import digest
from .motion import decode, project, source
from .records import ROOT

CAMS = ("front", "left")
THETA = np.arange(16) * np.pi / 16
DIR = np.stack([np.cos(THETA), np.sin(THETA)], 1)


def observation(frame, expected):
    """Segment the colored item near the first touch. No object name or label."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 60, 34), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    groups, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    options = []
    for g in groups:
        area = cv2.contourArea(g)
        x, y, w, h = cv2.boundingRect(g)
        if (
            area < 160
            or min(w, h) < 12
            or max(w, h) > 145
            or min(x, y) < 1
            or x + w >= 640
            or y + h >= 480
        ):
            continue
        uv = g[:, 0, :].astype(float)
        a = uv @ DIR.T
        lo, hi = a.min(0), a.max(0)
        center = ((lo + hi) * 0.5) @ DIR * (2 / len(DIR))
        distance = np.linalg.norm(center - expected)
        if distance > 48:
            continue
        options.append((distance - 6 * np.log(area), center, hi - lo + 1, g, area))
    if not options:
        return
    _, center, width, g, area = min(options, key=lambda x: x[0])
    mask[:] = 0
    cv2.drawContours(mask, [g], -1, 255, -1)
    return {
        "center": center,
        "width": width,
        "contour": g,
        "area": area,
        "mask": mask,
        "frame": frame,
    }


def observe(clips, rec):
    """Only decode frames up to each first contact. Never use a later observation."""
    jobs = {}
    for c in clips:
        c.images = {}
        a = c.meta["start"]
        for k in (0, 4, 9, 15, 22):
            if a >= k:
                jobs.setdefault(a - k, []).append(c)
    if not jobs:
        return
    for cam in CAMS:
        path = source(rec.ep, cam)
        if not path or digest(path) != rec.summary["replay_video_sha256"][cam]:
            raise ValueError(f"{cam} 缺失或已变化，无法估计初始姿态")
        for k, img in decode(path, max(jobs) + 1):
            for c in jobs.get(k, []):
                point = project((c.origin + [0, 0, 0.2])[None], cam)[0][0]
                obs = observation(img, point)
                if obs:
                    obs["index"] = k
                    obs["uv"] = point
                    c.images.setdefault(cam, []).append(obs)
    for c in clips:
        for cam in CAMS:
            seq = c.images.get(cam, [])
            if not seq or seq[-1]["index"] != c.meta["start"]:
                raise ValueError(
                    f"{c.meta['group']} {cam} 首帧轮廓不可靠，不能默认使用资产朝向"
                )
            # A pre-contact view can be less occluded, but a previous placement
            # should not be allowed to vote on the current grasp.
            end = seq[-1]
            stable = [
                v
                for v in seq
                if np.linalg.norm(v["center"] - end["center"]) < 7
                and np.median(abs(v["width"] - end["width"])) < 5
            ]
            c.images[cam] = end
            end["width_pool"] = np.percentile([s["width"] for s in stable], 75, axis=0)
            end["source_frames"] = [s["index"] for s in stable]


def biases(items):
    fit = [
        c
        for _, p, clips, _ in items
        if p["split"] == "fit"
        for c in clips
        if c.meta["part"] == "fit"
    ]
    if not fit:
        raise ValueError("无开发组标定相机")
    return {
        cam: np.median(
            [c.images[cam]["center"] - c.images[cam]["uv"] for c in fit], axis=0
        ).tolist()
        for cam in CAMS
    }


@lru_cache(maxsize=1)
def rotations():
    """Sample directions of the authored Z axis and roll around that axis."""
    angles = []
    for b in range(0, 181, 15):
        n = max(1, round(24 * np.sin(np.deg2rad(b))))
        angles.extend(
            (a, b, c) for a in np.arange(n) * 360 / n for c in range(0, 360, 15)
        )
    return Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()


def asset(p):
    path = ROOT / p["geometry"]["file"]
    if digest(path) != p["geometry"]["sha256"]:
        raise ValueError("资产变化，请重新运行 batch")
    path = path.with_name(p["name"] + ".obj")
    mesh = trimesh.load(path, force="mesh", process=False)
    xyz = np.asarray(mesh.vertices) * 1000
    if (
        not np.allclose(np.ptp(xyz, axis=0), p["geometry"]["dimensions_mm"], atol=0.1)
        or np.max(abs(xyz.max(0) + xyz.min(0))) > 0.5
    ):
        raise ValueError("渲染网格与接触网格轴向或中心不符")
    # Sparse support points, sampled uniformly in direction.
    t = np.arange(390) + 0.5
    h = 1 - 2 * t / len(t)
    unit = np.c_[
        np.sqrt(1 - h * h) * np.cos(2.4 * t), np.sqrt(1 - h * h) * np.sin(2.4 * t), h
    ]
    indices = (unit @ xyz.T).argmax(1)
    rgb = trimesh.visual.color.uv_to_color(
        mesh.visual.uv[indices], mesh.visual.material.image
    )[:, :3].astype(float)
    return xyz, xyz[indices], rgb, [digest(path), digest(path.with_name("skin.png"))]


def jacobian(x, cam):
    p = project(x[None] + np.r_[np.eye(3), -np.eye(3)] * 0.001, cam)[0]
    return (p[:3] - p[3:]) * 0.5


def visual_cost(points, rgb, rot, xyz, images):
    score = np.zeros(len(rot))
    for cam, m in images.items():
        j = jacobian(xyz, cam)
        q = rot.transpose(0, 2, 1) @ j
        obs = m["width_pool"]
        img = cv2.GaussianBlur(m["frame"], (5, 5), 1.5).astype(float)
        color = np.log((img[:, :, 1] + 12) / (img[:, :, 2] + 12))
        texture = np.log((rgb[:, 1] + 12) / (rgb[:, 0] + 12))
        # Unit vector toward the camera in object coordinates.
        view = np.cross(q[:, :, 1], q[:, :, 0])
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        for i in range(0, len(rot), 160):
            sl = slice(i, i + 160)
            uv = points @ q[sl]
            width = np.ptp(uv @ DIR.T, axis=1)
            # Defocus can add a roughly uniform rim to the object.
            err = width - obs * (np.median(width, axis=1) / np.median(obs))[:, None]

            score[sl] += np.mean(np.hypot(err, 1) - 1, axis=1)
            if np.std(texture) < 0.065:
                continue
            pix = np.rint(uv + m["center"]).astype(int)
            x, y = pix[:, :, 0].clip(0, 639), pix[:, :, 1].clip(0, 479)
            wt = np.clip(
                (view[sl] @ points.T) / np.linalg.norm(points, axis=1) - 0.3, 0, 1
            ) * (m["mask"][y, x] > 0)
            wt /= np.maximum(wt.sum(1, keepdims=True), 1)
            delta = np.minimum(abs(0.75 * texture - color[y, x]), 0.6)
            score[sl] += 9 * np.sum(delta * wt, axis=1)
    return score


def heights(xyz, rot):
    return -(rot[:, 2] @ xyz.T).min(1)


def signed(surface, rot, axes, center):
    local = (surface - center) @ rot
    rho = np.linalg.norm(local / axes, axis=-1)
    return (
        (rho - 1)
        * rho
        / np.maximum(np.linalg.norm(local / (axes * axes), axis=-1), 1e-8)
    )


def estimate(c, model, mesh):
    xyz, points, rgb, files = mesh
    axes = np.ptp(xyz, axis=0) * 0.5
    origin = c.origin + [0, 0, 0.2]
    rot = rotations()
    z = heights(points, rot)
    costs = visual_cost(points, rgb, rot, origin, c.images)
    # Stable support and first touch are weak priors. Do not force an
    # elongated object upright or assume a unique yaw for a round fruit.
    costs += 0.16 * (z - z.min()) + 3.4 * (1 - rot[:, 2, 2] ** 2)
    surf = c.paths["measured"][0] * 1000
    delta = model["pad"] * c.load[0] ** (2 / 3)
    center = np.r_[origin[:2] * 1000, 200 + z[0]]
    offsets = model["camera_bias_px"]
    for cam, v in c.images.items():
        h = jacobian(origin, cam)[2]
        px = v["uv"] + offsets[cam] + np.outer(z - 1000 * c.origin[2], h)
        costs += np.linalg.norm(px - v["center"], axis=1) * 0.06
    # Rank only from the initial two contacts, allowing modest pad offsets.
    for i in range(0, len(rot), 256):
        sl = slice(i, i + 256)
        rel = (
            surf[None]
            - np.c_[np.tile(center[:2], (len(z[sl]), 1)), 200 + z[sl]][:, None, None, :]
        )
        gaps = signed(rel, rot[sl, None], axes, 0).min(-1) + delta
        costs[sl] += 0.12 * abs(gaps.mean(1)) + 0.04 * abs(gaps[:, 0] - gaps[:, 1])
    j = np.argmin(costs)
    R = rot[j]
    center[2] = 200 + heights(xyz, R[None])[0]

    def residual(q):
        pos = np.r_[q[:2], center[2]]
        gap = signed(surf, R, axes, pos).min(1)
        pixels = [
            project(pos[None] * 0.001, k)[0][0] + offsets[k] - v["center"]
            for k, v in c.images.items()
        ]
        return np.r_[
            (pos[:2] - center[:2]) / 4,
            np.ravel(pixels) / 4,
            (gap + delta - q[2]) / 0.35,
            q[2] / 2,
        ]

    res = least_squares(
        residual,
        np.r_[center[:2], 0],
        bounds=(np.r_[center[:2] - 8, -3], np.r_[center[:2] + 8, 3]),
    )
    if not res.success:
        raise ValueError("首帧触觉和轮廓配准失败")
    center[:2] = res.x[:2]
    pos = center * 0.001
    pose = {
        "xyz_m": pos.tolist(),
        "axes_m": (axes * 0.001).tolist(),
        "wxyz": np.roll(Rotation.from_matrix(R).as_quat(), 1).tolist(),
        "skin_m": res.x[2] * 0.001,
        "cost": float(costs[j]),
        "default_cost": float(costs[0]),
        "support_mm": center[2] - 200,
        "asset_sha256": files,
        "gap_residual_mm": (res.fun[-3:-1] * 0.35).tolist(),
        "views": {},
    }
    for k, v in c.images.items():
        uv = project(pos[None], k)[0][0] + offsets[k]
        pose["views"][k] = {
            "frames": v["source_frames"],
            "bias_px": offsets[k],
            "center_px": v["center"].tolist(),
            "error_px": (uv - v["center"]).tolist(),
        }
    return pose


def outline(xyz, rotation, center, bias, cam):
    pixels = project(xyz @ rotation.T * 0.001 + center, cam)[0] + bias
    return cv2.convexHull(pixels.astype("float32"))[:, 0]


def residuals(hull, image):
    """Do not move or rescale the contour for IoU. Width residual discounts size."""
    mask = np.zeros_like(image["mask"])
    cv2.fillConvexPoly(mask, np.rint(hull).astype("int32"), 255)
    real = image["mask"]
    width = np.ptp(hull @ DIR.T, axis=0)
    observed = image["width"]
    return {
        "iou": float(np.count_nonzero(mask & real) / np.count_nonzero(mask | real)),
        "shape_px": float(
            np.mean(abs(width - observed * np.median(width) / np.median(observed)))
        ),
        "hull_px": hull.round(2).tolist(),
    }


def register(items, model):
    if "camera_bias_px" not in model:
        model["camera_bias_px"] = biases(items)
    for _, p, clips, _ in items:
        mesh = asset(p)
        for c in clips:
            pose = estimate(c, model, mesh)
            rot = Rotation.from_quat(np.roll(pose["wxyz"], -1)).as_matrix()
            for k, v in pose["views"].items():
                for label, matrix, center in [
                    ("default", np.eye(3), c.origin + [0, 0, 0.2]),
                    ("registered", rot, pose["xyz_m"]),
                ]:
                    v[label] = residuals(
                        outline(mesh[0], matrix, center, v["bias_px"], k), c.images[k]
                    )
            pose["axis_world"] = rot[:, np.argmax(pose["axes_m"])].tolist()
            c.pose = pose
            c.images = None
