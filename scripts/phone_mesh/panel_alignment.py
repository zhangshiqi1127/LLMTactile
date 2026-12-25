"""Dense alignment of printed surfaces on pairs of training frames."""

import cv2
import numpy as np
from evaluate import metrics, view
from mesh import project_mesh
from registration import Camera
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def align_panel(work, cam, data, tex, span=30, half_turn=False):
    """Fit yaw, tilt, roll, crop and perspective to silhouette and print.
    Re-rasterize at each scale so the lifted points remain visible.
    """
    from guided import boundary

    im = cv2.imread(str(work / "rgb" / (cam.name + ".png")))[:, :, ::-1].copy()
    mask = cv2.imread(str(work / "masks" / (cam.name + ".png")), 0) > 127
    h, w = mask.shape
    diam = np.sqrt(mask.sum())

    def feature(image, blur):
        a = image.astype("f")
        # Use a chromatic opponent channel as well as local contrast.
        g = a.mean(2)
        chroma = (a[:, :, 0] - a[:, :, 1]) / (a.max(2) + 15)
        k = cv2.GaussianBlur(g, (0, 0), blur * 3.6)
        return cv2.GaussianBlur(np.stack([chroma, g - k], axis=-1), (0, 0), blur)

    def apply(t):
        az, tilt, roll, dx, dy, scale, dolly = t
        K = cam.K.copy()
        K[:2, 2] += diam * np.array([dx, dy])
        K[0, 0] *= np.exp(dolly)
        K[1, 1] *= np.exp(dolly)
        R = (
            Rotation.from_euler("xz", [tilt, roll]).as_matrix()
            @ cam.R
            @ Rotation.from_euler("z", -az).as_matrix()
        )
        return Camera(cam.name, K, R, R.T @ cam.R @ cam.C * np.exp(dolly - scale))

    limits = np.array([np.deg2rad(span), 0.155, 0.098, 0.05, 0.05, 0.074, 0.50])
    t = np.zeros(7)
    sdf = cv2.distanceTransform(
        mask.astype("uint8"), cv2.DIST_L2, 5
    ) - cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)

    def score(t):
        render, inside = view(data, tex, apply(t), mask.shape)
        m = metrics(im, mask, render, inside)
        return (m["texture_ncc"] or 0), m["iou"]

    start = score(t)
    best = t
    end = start
    # A box can have the same outline at opposite azimuths. Compare only
    # texture taken from independent photographs, before local refinement.
    offset = 0.0
    if half_turn:
        flipped = score(np.r_[np.pi, t[1:]])
        if flipped[0] > max(0.25, start[0] + 0.12) and flipped[1] > start[1] - 0.012:
            offset = np.pi
            best = np.r_[offset, t[1:]]
            end = flipped

    def refine_level(t, scale):
        def shifted(par):
            return apply(np.r_[offset + par[0], par[1:]])

        current = shifted(t)
        dep, _ = project_mesh(data, current, h, w)
        model, inside = view(data, tex, current, mask.shape)
        trim = (
            cv2.distanceTransform((mask & inside).astype("uint8"), cv2.DIST_L2, 3)
            > 0.076 * diam
        )
        y, x = np.where(trim)
        step = max(1, len(x) // 3800)
        x = x[::step]
        y = y[::step]
        if len(x) < 256:
            return None

        def points(xy):
            return (
                current.C
                + (
                    np.c_[xy, np.ones(len(xy))]
                    @ np.linalg.inv(current.K).T
                    * dep[xy[:, 1].astype(int), xy[:, 0].astype(int), None]
                )
                @ current.R
            )

        pts = points(np.c_[x, y] + 0.5)
        edge = points(boundary(inside.astype("uint8"))[::4])
        blur = max(0.85, diam * scale)
        sample = feature(im, blur)
        template = feature(model, blur)[y, x]

        def norm(a):
            return (a - a.mean(0)) / a.std(0).clip([0.055, 3])

        target = norm(template)

        def loss(par):
            trial = shifted(par)
            xy = (trial.project(pts) - 0.5).T[::-1]
            cols = np.stack(
                [
                    map_coordinates(ch, xy, output=float, order=1, mode="nearest")
                    for ch in sample.transpose(2, 0, 1)
                ],
                axis=1,
            )
            resid = (norm(cols) - target) * [min(1, scale / 0.014), 1]
            dist = map_coordinates(
                sdf,
                (trial.project(edge) - 0.5).T[::-1],
                order=1,
                output=float,
                mode="nearest",
            )
            return np.r_[
                resid.ravel(),
                dist / (0.054 * diam) * np.sqrt(len(x) / len(edge)),
                par / limits * np.sqrt(len(x)) * 0.16,
            ]

        if scale == 0.029:
            t = min(
                [np.r_[a, t[1:]] for a in np.linspace(-0.99, 0.99, 15) * limits[0]],
                key=lambda p: np.mean(loss(p) ** 2),
            )
        return least_squares(
            loss, t, bounds=(-limits, limits), max_nfev=11, ftol=5e-5
        ).x

    for scale in [0.029, 0.014, 0.006, 0.003]:
        t = refine_level(t, scale)
        if t is None:
            return None
        actual = np.r_[offset + t[0], t[1:]]
        candidate = score(actual)
        if candidate[0] > end[0] and candidate[1] > start[1] - 0.012:
            end = candidate
            best = actual
    return apply(best), {
        "yaw_deg": round(float(np.rad2deg(best[0])), 2),
        "ncc": [start[0], end[0]],
        "iou": [start[1], end[1]],
    }


def reliable(a, b):
    return abs(a["yaw_deg"] - b["yaw_deg"]) <= 6 and all(
        m["iou"][1] >= m["iou"][0] - 0.012 and m["ncc"][1] > m["ncc"][0] + 0.02
        for m in (a, b)
    )


def refine(work, cams, cfg, data, pairs):
    from texture import bake

    style = cfg["appearance"]
    flat = bool(style.get("faces"))
    if flat:
        if any(not panel["view"].startswith("p") for panel in style["faces"].values()):
            raise ValueError("平面印刷对齐只接受独立照片面板")
    elif not style.get("wrap") or not all(
        "rails" in p or "curves" in p for p in style["wrap"]
    ):
        raise ValueError("印刷对齐需要由独立边界曲线定义的展开图")
    if any(
        k not in cams or k in cfg["holdout"] for pair in pairs.values() for k in pair
    ):
        raise ValueError("只能用邻近训练帧进行印刷对齐")
    if flat:
        # Never use the target frame to paint its own reference.
        cfg = {
            **cfg,
            "texture_views": [v for v in cfg["texture_views"] if v.startswith("p")],
        }
    tex, _ = bake(work, cams, cfg, data, 1536)
    diagnostics = {}
    for key, (a, b) in pairs.items():
        first = align_panel(work, cams[a], data, tex, half_turn=flat)
        second = align_panel(work, cams[b], data, tex, half_turn=flat)
        if not first or not second:
            continue
        accept = reliable(first[1], second[1])
        diagnostics[key] = {"accepted": accept, "training": {a: first[1], b: second[1]}}
        if accept:
            cams[a], cams[b] = first[0], second[0]
    return diagnostics
