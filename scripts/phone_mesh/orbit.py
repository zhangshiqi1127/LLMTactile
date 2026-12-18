"""Estimate view rotations from normalized crops of a handheld orbit.

A contour ellipse removes object translation, zoom and much of the foreshortening.
Robustly fit rotations to forward/backward checked optical flow on the visible cap.
Only the continuous tracks are chained. Occlusions split tracks into separate passes.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice

import cv2
import numpy as np


@dataclass
class Frame:
    key: str
    center: np.ndarray
    axes: np.ndarray
    detail: np.ndarray
    valid: np.ndarray
    depth_ratio: float
    quality: float
    visible: float
    clipped: bool
    R: np.ndarray | None = None


def color_model(images):
    """Dominant central chromatic direction. Fall back to lightness on a neutral target."""
    centers = []
    borders = []
    for im in images:
        small = cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA).astype("f")
        centers.append(small[30:66, 30:66].reshape(-1, 3))
        borders.append(small[:, [0, -1]].reshape(-1, 3))
    center = np.median(np.vstack(centers), axis=0)
    chroma = center - center.mean()
    if np.ptp(chroma) < 36:
        return {"neutral": float(center.mean()), "bg": float(np.median(borders))}
    return {"axis": (chroma / np.linalg.norm(chroma)).tolist()}


def mask_for(im, model):
    small = cv2.resize(im, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    pixels = small.astype("f")
    if "axis" in model:
        power = pixels @ np.array(model["axis"], np.float32)
        tone = pixels.max(2)
        signal = power / (tone + 35)
        h, w = signal.shape
        mid = signal[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        threshold = np.clip(np.percentile(mid, 80) * 0.59, 0.15, 0.38)
        fg = (signal > threshold * 0.79) & (
            power > max(19, 0.4 * np.percentile(power[::4, ::4], 97))
        )
    else:
        level = (model["neutral"] + model["bg"]) * 0.5
        fg = (pixels.mean(2) > level) == (model["neutral"] > model["bg"])
    fg = cv2.morphologyEx(
        fg.astype("uint8"), cv2.MORPH_OPEN, cv2.getStructuringElement(2, (7, 7))
    )
    contours = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return np.zeros(im.shape[:2], np.uint8)
    mask = cv2.drawContours(
        np.zeros_like(fg), [max(contours, key=cv2.contourArea)], -1, 255, -1
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(2, (9, 9)))
    return cv2.resize(mask, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)


def ellipse(mask):
    h, w = mask.shape
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return
    co = max(contours, key=cv2.contourArea)
    if cv2.contourArea(co) < 0.025 * w * h:
        return
    points = co[:, 0]
    edge = points[np.all((points > 4) & (points < [w - 5, h - 5]), 1)]
    if len(edge) < 100:
        return
    fit = edge
    for _ in range(3):
        (x, y), (b, a), theta = cv2.fitEllipse(fit)
        if not (30 < b <= a < max(w, h) * 1.3) or b / a < 0.47:
            return
        c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
        A = np.array([[c, -s], [s, c]])
        T = A @ np.diag([b / 2, a / 2]) @ A.T
        err = abs(np.linalg.norm((edge - [x, y]) @ np.linalg.inv(T), axis=1) - 1)
        fit = edge[err < 0.06]
        if len(fit) < 80:
            return
    visible = cv2.contourArea(co) / (np.pi * b * a / 4)
    if visible < 0.52 or np.mean(err > 0.085) > 0.34:
        return
    return np.array([x, y]), T, visible


def analyze(im, key, model, mask=None):
    if mask is None:
        mask = mask_for(im, model)
    result = ellipse(mask)
    if result is None:
        return
    center, T, visible = result
    A = T / 200
    mapping = np.c_[A, center - A @ np.array([224, 224])]
    crop = cv2.warpAffine(im, mapping, (448, 448), flags=17)
    inside = cv2.warpAffine(mask, mapping, (448, 448), flags=16)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype("f")
    g = cv2.GaussianBlur(g, (0, 0), 0.65)
    detail = g - cv2.GaussianBlur(g, (0, 0), 5)
    local = cv2.GaussianBlur(abs(detail), (0, 0), 6)
    enhanced = (128 + 45 * detail / (3 + local)).clip(0, 255).astype("uint8")
    good = inside > 0
    if "axis" in model:
        valid = crop.astype("f") @ np.array(model["axis"], "f")
        good &= valid > np.percentile(valid[good], 50) * 0.48
    central = local[112:336, 112:336]
    quality = float(np.median(central)) * min(1.0, visible) ** 3
    focal = max(im.shape) * (1.42 if key.startswith("p") else 0.94)
    return Frame(
        key,
        center,
        T,
        enhanced,
        good,
        float(np.clip(T.trace() / (2 * focal), 0.045, 0.4)),
        quality,
        visible,
        bool(mask[[0, -1]].any() or mask[:, [0, -1]].any()),
    )


def lift(x, d):
    xy = (x - 224) / 200.0
    r2 = np.sum(xy**2, axis=1, keepdims=True)
    z = (d * r2 + (1 - d * d) * np.sqrt((1 - r2).clip(0))) / (1 - d * d + d * d * r2)
    return np.hstack([xy * (1 - d * z) / np.sqrt(1 - d * d), -z])


def rotation(x, y, initial=None):
    R = np.eye(3) if initial is None else initial
    for t in [0.085, 0.04, 0.022, 0.014, 0.009]:
        err = np.linalg.norm(x @ R.T - y, axis=1)
        weight = 1 / (1 + (err / t) ** 2)
        u, _, v = np.linalg.svd((y * weight[:, None]).T @ x)
        u[:, -1] *= np.sign(np.linalg.det(u @ v))
        R = u @ v
    return R, np.linalg.norm(x @ R.T - y, axis=1)


def track(a, b):
    if a is None or b is None:
        return None, 0
    grid = np.stack(
        np.meshgrid(np.arange(56, 400, 14), np.arange(56, 400, 14)), axis=2
    ).reshape(-1, 2)
    x = grid[
        (np.linalg.norm(grid - 224, axis=1) < 158) & a.valid[grid[:, 1], grid[:, 0]]
    ].astype("f")
    if len(x) < 24:
        return None, 0
    opts = {"winSize": (23, 23), "maxLevel": 2}
    y, ok, err = cv2.calcOpticalFlowPyrLK(a.detail, b.detail, x, None, **opts)
    back, ok1, _ = cv2.calcOpticalFlowPyrLK(b.detail, a.detail, y, None, **opts)
    keep = (
        (np.linalg.norm(back - x, axis=1) < 1.5)
        & (np.linalg.norm(y - 224, axis=1) < 175)
        & (err[:, 0] < 26)
        & (ok[:, 0] > 0)
        & (ok1[:, 0] > 0)
    )
    if keep.sum() < 10:
        return None, 0
    R, e = rotation(lift(x[keep], a.depth_ratio), lift(y[keep], b.depth_ratio))
    return R, int((e < 0.016).sum())


def video_frames(path, step):
    cap = cv2.VideoCapture(str(path))
    try:
        i = 0
        while cap.grab():
            if i % step == 0:
                yield f"v{i:04d}", cap.retrieve()[1]
            i += 1
    finally:
        cap.release()


def motion(video, model):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    step = max(2, round(fps / 15))
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(10) as pool:
        frames = []
        stream = video_frames(video, step)
        while chunk := list(islice(stream, 24)):
            frames.extend(
                pool.map(lambda item: analyze(item[1], item[0], model), chunk)
            )
        pairs = list(pool.map(track, frames, frames[1:]))
    groups = []
    chain = []
    for i, frame in enumerate(frames):
        R, score = pairs[i - 1] if i else (None, 0)
        if score < 9 or R is None:
            if chain:
                groups.append(chain)
            chain = []
        if frame is not None:
            frame.R = R @ chain[-1].R if chain else np.eye(3)
            chain.append(frame)
    if chain:
        groups.append(chain)
    # Attempt to bridge a short dropout only if the actual endpoints still match.
    merged = []
    for group in groups:
        if len(group) < 3:
            continue
        if merged:
            left = merged[-1][-1]
            if number(group[0]) - number(left) <= 6 * step:
                R, score = track(left, group[0])
                if score < 20:
                    # Local descriptors recover direction when flow is ambiguous
                    # across rapidly changing projections of edges or corners.
                    right = group[0]
                    result = relative_pose(
                        left, right, {f.key: features(f) for f in (left, right)}
                    )
                    if result and result[0] >= 30 and result[1] > 50:
                        score, _, _, R = result
                if score >= 20:
                    for f in group:
                        f.R = f.R @ R @ left.R
                    merged[-1].extend(group)
                    continue
        merged.append(group)
    return sorted(merged, key=len, reverse=True), step


def number(frame):
    return int(frame.key[1:])


def metric(group):
    # Estimate a positive definite shape tensor from the contour ellipses.
    mats = np.array(
        [
            f.axes @ f.R[:2] / np.sqrt(np.linalg.det(f.axes))
            for f in group
            if f.visible > 0.93
        ]
    )
    if len(mats) < 6:
        return np.eye(3)
    from scipy.optimize import least_squares

    def sym(v):
        x, y, xy, xz, yz = v
        return np.array([[1 + x, xy, xz], [xy, 1 + y, yz], [xz, yz, 1 - x - y]])

    def errors(v):
        pred = mats @ sym(v) @ mats.transpose(0, 2, 1)
        return np.r_[pred[:, 0, 0] - pred[:, 1, 1], 2 * pred[:, 0, 1], 0.45 * v]

    q = sym(least_squares(errors, np.zeros(5), loss="soft_l1", f_scale=0.04).x)
    val, basis = np.linalg.eigh(q)
    return (basis / np.sqrt(val.clip(0.45, 2))) @ basis.T


def orient(group):
    S = metric(group)
    val, basis = np.linalg.eigh(S)
    z = basis[:, np.argmax(abs(val - np.median(val)))]
    if abs(z[2]) < 0.65 or np.ptp(val) < 0.05:
        z = np.array([0, 0, -1.0])
    if z[2] > 0:
        z = -z
    x = np.array([1.0, 0, 0])
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    axes = np.stack([np.cross(y, z), y, z])
    return axes, val / np.median(val)


def features(frame):
    good = np.zeros_like(frame.detail)
    cv2.circle(good, (224, 224), 182, 255, -1)
    kp, d = cv2.SIFT_create(nfeatures=1650, contrastThreshold=0.02).detectAndCompute(
        frame.detail, good
    )
    if d is None or len(d) < 8:
        return None
    return np.array([k.pt for k in kp]), np.sqrt(d / d.sum(1, keepdims=True))


def relative_pose(a, b, feats):
    if feats[a.key] is None or feats[b.key] is None:
        return
    x, desc = feats[a.key]
    y, target = feats[b.key]
    pairs = cv2.BFMatcher().knnMatch(desc, target, k=2)
    selected = [k for k, h in pairs if k.distance < 0.91 * h.distance]
    if len(selected) < 9:
        return
    p = x[[k.queryIdx for k in selected]]
    q = y[[k.trainIdx for k in selected]]
    M, mask = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=6)
    if M is None or not 0.65 < np.linalg.det(M[:, :2]) < 1.45 or mask.sum() < 7:
        return
    keep = mask.ravel() > 0
    X, Y = lift(p, a.depth_ratio), lift(q, b.depth_ratio)
    R, _ = rotation(X[keep], Y[keep])
    err = np.linalg.norm(X @ R.T - Y, axis=1)
    ok = err < 0.036
    if ok.sum() < 7:
        return
    R, err = rotation(X[ok], Y[ok], R)
    spread = np.linalg.norm(np.std(p[ok], axis=0))
    return int(ok.sum()), float(spread), b.key, R


def match_photos(photos, groups):
    # Match stills to subsampled video and propagate reliable poses once between stills.
    refs = [f for g in groups for f in g[:: max(2, len(g) // 88)]]
    frames = photos + refs
    index = {f.key: f for f in frames}
    with ThreadPoolExecutor(10) as pool:
        feats = dict(zip(index, pool.map(features, frames)))
        scores = {}
        for photo in photos:
            options = pool.map(
                lambda ref, photo=photo: relative_pose(photo, ref, feats),
                [f for f in frames if f.key != photo.key],
            )
            scores[photo.key] = sorted([m for m in options if m], reverse=True)
    matched = {}
    for _ in range(2):
        assigned = []
        for photo in photos:
            if photo.R is not None:
                continue
            for count, spread, ref, R in scores[photo.key]:
                if count >= 10 and spread > 30 and index[ref].R is not None:
                    assigned.append((photo, R.T @ index[ref].R))
                    matched[photo.key] = {
                        "ref": ref,
                        "inliers": count,
                        "spread_px": round(spread, 1),
                    }
                    break
        for frame, matrix in assigned:
            frame.R = matrix
    return matched
