"""Resolve ambiguous silhouette views using only positive surface correspondences."""

import cv2
import numpy as np
from guided import frame, init_pose
from mesh import project_mesh
from scipy.optimize import least_squares


def describe(im, mask):
    # Normalize apparent scale before matching phone video to still photographs.
    x, y, w, h = cv2.boundingRect(mask)
    factor = 430 / max(w, h)
    gray = cv2.cvtColor(im[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=factor, fy=factor)
    contrast = cv2.createCLAHE(4, (8, 8)).apply(scaled)
    inner = cv2.resize(mask[y : y + h, x : x + w], scaled.shape[::-1])
    inner = cv2.erode(inner, np.ones((33, 33), "uint8"), borderValue=0)
    kp, desc = cv2.SIFT_create(
        nfeatures=1200, contrastThreshold=0.012
    ).detectAndCompute(contrast, inner)
    return (np.float32([p.pt for p in kp]).reshape(-1, 2) + 0.5) / factor + [x, y], desc


def matches(a, b):
    pa, da = a
    pb, db = b
    if min(len(pa), len(pb)) < 12:
        return None
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [p for p, q in pairs if p.distance < 0.82 * q.distance]
    if len(good) < 12:
        return None
    src = pa[[p.queryIdx for p in good]]
    dst = pb[[p.trainIdx for p in good]]
    # Reject point clusters, many-to-one false matches and reflections.
    transform, ok = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=3.8)
    if transform is None or np.linalg.det(transform[:, :2]) <= 0:
        return None
    ok = ok.ravel() > 0
    if ok.sum() < max(12, len(good) * 0.16):
        return None
    src, dst = src[ok], dst[ok]
    if len(np.unique(np.floor(dst / 3), axis=0)) < 10:
        return None
    return src, dst


class Anchor:
    """Lift feature points from the broad face, then fit directions for matching views."""

    def __init__(self, body, ref, im):
        _, pose, _, _, mask = ref
        self.descriptors = describe(im, mask)
        self.body = body
        params = init_pose(body, {"pose": pose}, mask)
        self.cam = frame("", params, max(mask.shape))
        data = body, None, body.faces, np.zeros((len(body.vertices), 2)), None
        self.depth = project_mesh(data, self.cam, *mask.shape)[0]

    def locate(self, im, mask):
        points = matches(self.descriptors, describe(im, mask))
        if points is None:
            return None
        src, dst = points
        cam = self.cam
        z = self.depth[src[:, 1].astype(int), src[:, 0].astype(int)]
        ok = z < 1e4
        if ok.sum() < 10:
            return None
        xyz = (
            cam.C
            + (np.c_[src[ok], np.ones(ok.sum())] @ np.linalg.inv(cam.K).T * z[ok, None])
            @ cam.R
        )
        dst = dst[ok]
        x, y, w, h = cv2.boundingRect(mask)
        size = max(mask.shape)
        span = max(w, h)
        if cv2.contourArea(cv2.convexHull(dst.astype("f"))) < 0.024 * w * h:
            return None
        # Camera roll is poorly constrained by a nearly circular silhouette.
        # Fit the labelled surface points from both possible pitch directions.
        angles = np.deg2rad(np.arange(-180, 180, 15))
        az = np.tile(angles, 7)
        el = np.repeat(np.deg2rad([10, 25, 40, 55, 68, 78, 88]), len(angles))
        right = np.stack([np.cos(az), np.sin(az), az * 0], 1)
        up = np.stack(
            [-np.sin(az) * np.sin(el), np.cos(az) * np.sin(el), np.cos(el)], 1
        )
        v = xyz - xyz.mean(0)
        proj = v @ right.T - 1j * (v @ up.T)
        target = (dst - dst.mean(0)) @ [1, 1j]
        rot = (proj.conj() * target[:, None]).sum(0)
        scale = np.sqrt(
            (abs(target) ** 2).sum() / np.maximum((abs(proj) ** 2).sum(0), 1e-9)
        )
        err = np.mean(
            abs(proj * scale * np.exp(1j * np.angle(rot)) - target[:, None]), 0
        )
        j = err.argmin()
        initial = np.rad2deg([az[j], el[j], np.angle(rot[j])])
        center = np.array([x + w * 0.5, y + h * 0.5]) / size
        seed = np.r_[initial, center, np.log(0.5 * span / size), np.log(1.25)]

        def residual(p):
            cam = frame("", p, size)
            r = (cam.project(xyz) - dst) / span
            return np.r_[
                r.ravel() / np.sqrt(len(r)),
                (p - seed) / [1800, 1100, 1800, 0.9, 0.9, 3, 8],
            ]

        fit = least_squares(residual, seed, max_nfev=25)
        p = fit.x
        if not 0 < p[1] < 110 or np.linalg.norm(fit.fun) > 0.065:
            return None
        # Verify the silhouette too. Correspondences on a small patch are ambiguous.
        params = init_pose(self.body, {"pose": p[:3]}, mask)
        c = frame("", params, size)
        xy = c.project(self.body.vertices)
        poly = cv2.convexHull(np.rint(xy).astype("int32"))
        pred = cv2.fillConvexPoly(np.zeros_like(mask), poly, 255)
        if cv2.countNonZero(mask & pred) < 0.75 * cv2.countNonZero(mask | pred):
            return None
        landmarks = np.c_[xyz * 2 / self.body.extents, dst * 300 / size]
        return p[:3], np.round(landmarks[:: max(1, len(landmarks) // 32)], 4).tolist()


def floor_disk(im, mask, inside):
    """Localize a circular floor near the pole to disambiguate roll and tilt."""
    x, y, w, h = cv2.boundingRect(mask)
    diameter = max(w, h)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    center = np.array([x + w / 2, y + h / 2])
    scale = 180 / diameter
    crop = cv2.warpAffine(
        gray, np.column_stack((np.eye(2) * scale, 110 - scale * center)), (220, 220)
    ).astype("f")
    blur = cv2.GaussianBlur(crop, (5, 5), 1.1)
    edge = np.hypot(cv2.Sobel(blur, -1, 1, 0), cv2.Sobel(blur, -1, 0, 1))
    edge = np.minimum(edge, 100.0)
    best = 0.0
    yy, xx = np.mgrid[:220, :220] - 110
    r = np.hypot(xx, yy)
    for rad in range(35, 58) if inside else range(50, 75):
        ker = np.zeros((2 * rad + 1,) * 2, "f")
        cv2.circle(ker, (rad, rad), rad, 1.0, 2)
        m = cv2.filter2D(edge, -1, ker / ker.sum()) - 0.24 * r
        m[r + rad > (83 if inside else 95)] = 0
        y, x = np.unravel_index(m.argmax(), m.shape)
        if m[y, x] > best:
            best = m[y, x]
            diameter_ratio = rad / 90
            offset = np.array([x - 110, y - 110])
    if best < max(30.0, 1.4 * np.median(edge[r < 75])):
        return
    return center + offset / scale, offset, diameter_ratio


def floor_hint(im, mask, entry, inside, aspect):
    obs = floor_disk(im, mask, inside)
    if obs is None:
        return
    disk, offset, _ = obs
    tilt = np.rad2deg(
        np.arccos(np.clip(np.linalg.norm(offset) / (180 * aspect), 0, 0.46))
    )
    entry["pose"][1] = round(float(tilt if inside else -tilt), 3)
    if np.linalg.norm(offset) > 3:
        entry["pose"][2] = round(
            float(np.degrees(np.arctan2(-offset[0], offset[1]))), 3
        )
    entry["landmarks"] = [
        [0, 0, -1, *np.round(disk * 300 / max(mask.shape), 3).tolist()]
    ]
