"""Use repeatable, spatially distributed printed details to constrain training cameras."""

import cv2
import numpy as np
from evaluate import view
from mesh import project_mesh
from registration import Camera
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from texture import bake


def correspondences(observed, projected, inside):
    sift = cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.018)
    mask = (cv2.distanceTransform(inside.astype("uint8"), cv2.DIST_L2, 3) > 8).astype(
        "uint8"
    ) * 255
    a, da = sift.detectAndCompute(cv2.cvtColor(projected, cv2.COLOR_RGB2GRAY), mask)
    b, db = sift.detectAndCompute(cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY), mask)
    if min(len(a), len(b)) < 12:
        return None
    matcher = cv2.BFMatcher()
    pairs = matcher.knnMatch(da, db, k=2)
    back = matcher.match(db, da)
    src = []
    dst = []
    for first, second in pairs:
        i, j = first.queryIdx, first.trainIdx
        if first.distance >= 0.81 * second.distance or back[j].trainIdx != i:
            continue
        if np.linalg.norm(np.subtract(a[i].pt, b[j].pt)) > 0.06 * max(mask.shape):
            continue
        src.append(a[i].pt)
        dst.append(b[j].pt)
    if len(src) < 10:
        return None
    a = np.asarray(src) + 0.5
    b = np.asarray(dst) + 0.5
    # Exclude repeated text and ambiguous logo correspondences.
    _, ok = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=6)
    if ok is None or ok.sum() < 10:
        return None
    ok = ok.ravel() > 0
    a = a[ok]
    b = b[ok]
    if cv2.contourArea(cv2.convexHull(a.astype("f"))) < 0.022 * inside.sum():
        return None
    return a, b


def refine_camera(work, cam, data, tex):
    name = cam.name
    observed = cv2.imread(str(work / f"rgb/{name}.png"))
    mask = cv2.imread(str(work / f"masks/{name}.png"), 0) > 0
    depth, _ = project_mesh(data, cam, *mask.shape)
    rgb, visible = view(data, tex, cam, mask.shape)
    pts = correspondences(observed, rgb, visible & mask)
    if pts is None:
        return None
    x, y = pts
    z = depth[x[:, 1].astype(int), x[:, 0].astype(int)]
    xyz = (
        cam.C
        + (np.c_[x, np.ones(len(x))] @ np.linalg.inv(cam.K).T * z[:, None]) @ cam.R
    )
    # Keep the projected boundary tied to image evidence while shifting details.
    from guided import boundary

    xy = boundary(visible.astype("uint8"))[::6]
    depth_values = depth[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    rim = (
        cam.C
        + (np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(cam.K).T * depth_values[:, None])
        @ cam.R
    )
    sdf = cv2.distanceTransform(
        mask.astype("uint8"), cv2.DIST_L2, 5
    ) - cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
    sdf = sdf.astype(float)
    from scipy.ndimage import map_coordinates

    def apply(par):
        R = Rotation.from_rotvec(par[:3]).as_matrix() @ cam.R
        K = cam.K.copy()
        K[:2, 2] += par[3:5]
        return Camera(name, K, R, R.T @ cam.R @ cam.C * np.exp(par[5]))

    def loss(t):
        trial = apply(t)
        d = map_coordinates(
            sdf, (trial.project(rim)[:, ::-1] - 0.5).T, order=1, mode="nearest"
        )
        return np.r_[
            ((trial.project(xyz) - y) / np.sqrt(len(x))).ravel(),
            t / [0.036, 0.036, 0.018, 6, 6, 0.025],
            1.45 * d / np.sqrt(len(d)),
        ]

    initial = np.median(np.linalg.norm(x - y, axis=1))
    sol = least_squares(loss, np.zeros(6), max_nfev=20)
    new = apply(sol.x)
    error = np.median(np.linalg.norm(new.project(xyz) - y, axis=1))

    def overlap(m):
        return (m & mask).sum() / (m | mask).sum()

    before = overlap(visible)
    after = overlap(project_mesh(data, new, *mask.shape)[0] < 1e4)
    if error > initial * 0.84 or after < before - 0.014:
        return None
    return new, {
        "matches": len(x),
        "median_px": [float(initial), float(error)],
        "training_iou": [float(before), float(after)],
    }


def align_print(work, cams, cfg, data, pairs):
    photos = [k for k in cfg["texture_views"] if k.startswith("p")]
    if not photos:
        return {}
    keys = {v for pair in pairs.values() for v in pair}
    if (keys | set(photos)) & set(cfg["holdout"]):
        raise ValueError("留出帧参与了纹理配准")
    tex, _ = bake(
        work, cams, dict(cfg, texture_views=photos, alignment_preview=True), data, 1024
    )
    accepted = {}
    for a, b in pairs.values():
        c1 = refine_camera(work, cams[a], data, tex)
        if not c1:
            continue
        c2 = refine_camera(work, cams[b], data, tex)
        if not c2:
            continue
        # Require consistent correction on either side of the evaluation frame.
        v = data[0].vertices
        diff = (c1[0].project(v) - cams[a].project(v)) - (
            c2[0].project(v) - cams[b].project(v)
        )
        if np.median(np.linalg.norm(diff, axis=1)) > 5:
            continue
        cams[a], accepted[a] = c1
        cams[b], accepted[b] = c2
    return accepted
