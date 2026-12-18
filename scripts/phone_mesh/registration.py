"""Register separate capture passes in an approximate unit-radius frame."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


@dataclass
class Camera:
    name: str
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray

    def change(self, center, scale, axes):
        return Camera(
            self.name, self.K, self.R @ axes.T, axes @ (self.C - center) / scale
        )

    def project(self, points):
        q = (points - self.C) @ self.R.T @ self.K.T
        return q[..., :2] / q[..., 2:]

    def ray(self, pixels):
        return unit(
            np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(self.K).T @ self.R
        )

    def lift(self, pixels):
        d = self.ray(pixels)
        mid = -d @ self.C
        return (
            self.C
            + d * (mid - np.sqrt(np.maximum(0, mid**2 - self.C @ self.C + 1)))[:, None]
        )


def support(cam, work, count=180):
    mask = cv2.imread(str(work / "masks" / f"{cam.name}.png"), 0)
    h, w = mask.shape
    hull = cv2.convexHull(cv2.findNonZero(mask))[:, 0].astype(float) + 0.5
    angles = np.arange(count) * 2 * np.pi / count
    nr = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    ex = hull[(nr @ hull.T).argmax(axis=1)]
    # Omit artificial silhouette along the image border.
    ok = np.all((ex > 6) & (ex < [w - 6, h - 6]), axis=1)
    lines = np.c_[nr, -(nr * ex).sum(axis=1)]
    return unit(lines[ok] @ cam.K @ cam.R)


def normalize(model, work):
    cams = {}
    rows = []
    for im in sorted(model.images.values(), key=lambda im: im.name):
        cam = Camera(
            Path(im.name).stem,
            im.camera.calibration_matrix(),
            im.cam_from_world().rotation.matrix(),
            im.projection_center(),
        )
        cams[cam.name] = cam
        n = support(cam, work)
        rows.append(np.c_[n, np.ones(len(n)), n @ cam.C])
    rows = np.vstack(rows)
    a, b = rows[:, :4], rows[:, 4]
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    x = least_squares(lambda z: a @ z - b, x, loss="soft_l1", f_scale=x[-1] * 0.025).x
    center, scale = x[:3], x[-1]
    cams = {k: c.change(center, scale, np.eye(3)) for k, c in cams.items()}
    xyz = np.array([p.xyz for p in model.points3D.values()])
    points = (xyz - center) / scale
    print(
        "sphere",
        x,
        "relative radii",
        np.percentile(np.linalg.norm(points, axis=1), [1, 10, 50, 90, 99]),
    )
    return cams, points, center, scale


def matches(db, models, groups):
    pixels = {i: db.read_keypoints(i)[:, :2] for m in models for i in m.images}
    pairs = []
    for i, im in models[0].images.items():
        for j, jm in models[1].images.items():
            a, b = Path(im.name).stem, Path(jm.name).stem
            match = db.read_matches(i, j)
            if len(match):
                pairs.append((a, b, pixels[i][match[:, 0]], pixels[j][match[:, 1]]))
    if not pairs:
        raise ValueError("No cross-pass matches")
    src, dst = [
        np.vstack([groups[t][p[t]].lift(p[2 + t]) for p in pairs]) for t in [1, 0]
    ]
    return pairs, src, dst


def fit_rot(src, dst):
    """Rotation only after normalization. Two correspondences form a basis."""
    rng = np.random.default_rng(123)

    def bases(x, i, j):
        a = unit(x[i])
        c = unit(np.cross(a, x[j]))
        return np.stack((a, np.cross(c, a), c), axis=1)

    i, j = rng.integers(0, len(src), size=(2, 55000))
    dot = lambda x: (x[i] * x[j]).sum(axis=1)
    a, b = dot(src), dot(dst)
    valid = (np.abs(a - b) < 0.10) & (abs(a) < 0.94)
    i, j = i[valid], j[valid]
    rot = bases(dst, i, j).transpose(0, 2, 1) @ bases(src, i, j)
    best = 0
    for k in range(0, len(rot), 64):
        r = rot[k : k + 64]
        d = np.einsum("bik,ik->bi", src @ r.transpose(0, 2, 1), dst)
        score = (d > 1 - 0.09**2 / 2).sum(axis=1)
        if score.max() > best:
            best = score.max()
            R = r[score.argmax()]
    if best < 12:
        raise ValueError("Insufficient evidence for cross-pass rotation")
    for tol in [0.13, 0.10, 0.08]:
        inlier = np.linalg.norm(src @ R.T - dst, axis=1) < tol
        R = Rotation.align_vectors(dst[inlier], src[inlier])[0].as_matrix()
    print("rotation inliers", best, len(src), R)
    return R


def load_groups(work, config):
    import pycolmap as pc

    paths = sorted(p.parent for p in (work / "sparse").glob("*/images.bin"))
    models = [pc.Reconstruction(p) for p in paths]
    models.sort(
        key=lambda m: (
            -sum(Path(im.name).stem in config["top_tip"] for im in m.images.values())
        )
    )
    if len(models) not in (1, 2):
        raise ValueError(
            f"Expected one connected capture or two passes. Got {len(models)}."
        )
    if len(models) == 2:
        for c in models[1].cameras.values():
            if c.camera_id in models[0].cameras:
                c.params = models[0].cameras[c.camera_id].params
        opt = pc.BundleAdjustmentOptions(refine_focal_length=False, print_summary=False)
        pc.bundle_adjustment(models[1], opt)
    groups, clouds, centers, scales = zip(*(normalize(m, work) for m in models))
    if len(models) == 2:
        db = pc.Database.open(work / "sfm.db")
        pairs, src, dst = matches(db, models, groups)
        R, offset, scale = align(groups, pairs, fit_rot(src, dst))
    else:
        R, offset, scale = np.eye(3), np.zeros(3), 1.0
    return models, groups, clouds, centers, scales, R, offset, scale


def triangulate(cams, observations):
    if len(observations) < 2:
        raise ValueError("At least two views per anchor required")

    def f(x):
        return np.concatenate(
            [cams[k].project(x) - uv for k, uv in observations.items()]
        )

    p = least_squares(f, np.zeros(3), loss="soft_l1", f_scale=3)
    print("anchor", p.x, p.fun.round(1))
    return p.x


def align(groups, pairs, R):
    # Refine the similarity between groups using cross-pass ray intersections.
    rays = []
    for a, b, u, v in pairs:
        ca, cb = groups[0][a], groups[1][b]
        ra, rb = ca.ray(u), cb.ray(v)
        near = ca.lift(u)
        far = cb.lift(v)
        for i in np.where(np.linalg.norm(near - far @ R.T, axis=1) < 0.135)[0]:
            rays.append([ca.C, cb.C, ra[i], rb[i]])
    if len(rays) < 12:
        raise ValueError("Too few cross-pass rays")
    A, B, U, V = np.array(rays).transpose(1, 0, 2)

    def unpack(q):
        return Rotation.from_rotvec(q[:3]).as_matrix() @ R, q[3:6], 1 + q[6]

    def residuals(q):
        rot, off, s = unpack(q)
        v = V @ rot.T
        delta = B @ rot.T * s + off - A
        norm = unit(np.cross(v, U))
        return np.sum(norm * delta, axis=1)

    q = np.zeros(7)
    for tol in [0.04, 0.016, 0.006]:
        prior = np.array([0.06] * 3 + [0.04] * 3 + [0.025])
        q = least_squares(
            lambda q, prior=prior, tol=tol: np.r_[residuals(q), q / prior * tol * 1.5],
            q,
            loss="cauchy",
            f_scale=tol,
        ).x
    print("refined similarity", q.round(4), "inliers", sum(abs(residuals(q)) < 0.012))
    if sum(abs(residuals(q)) < 0.012) < 12:
        raise ValueError("Unreliable pass alignment")
    return unpack(q)


def localize(work, models, centers, scales, name):
    """PnP against a frozen training cloud. Test images never enter bundle adjustment."""
    import pycolmap as pc
    from capture import enhance

    img = cv2.imread(str(work / f"rgb/{name}.png"))
    mask = cv2.erode(
        cv2.imread(str(work / f"masks/{name}.png"), 0), np.ones((31, 31), np.uint8)
    )
    opt = pc.FeatureExtractionOptions()
    extractor = pc.Sift(options=opt, device=pc.Device.cpu)
    key, des = extractor.extract(enhance(img))
    ok = mask[key[:, 1].astype(int), key[:, 0].astype(int)] > 0
    key = key[ok, :2]
    des = des[ok] * 512
    db = pc.Database.open(work / "sfm.db")
    best = None
    for g, m in enumerate(models):
        all_desc, all_xyz = [], []
        for i, im in sorted(m.images.items()):
            valid = [
                (j, p.point3D_id) for j, p in enumerate(im.points2D) if p.has_point3D()
            ]
            if not valid:
                continue
            all_desc.append(db.read_descriptors(i).data[[j for j, _ in valid]])
            all_xyz.extend([m.points3D[idx].xyz for _, idx in valid])
        desc = np.vstack(all_desc).astype(np.float32)
        xyz = (np.stack(all_xyz) - centers[g]) / scales[g]
        camera = next(
            (
                im.camera
                for im in m.images.values()
                if im.name.startswith("photo/" if name.startswith("p") else "video/")
                and (im.camera.height, im.camera.width) == img.shape[:2]
            ),
            None,
        )
        if camera is None:
            continue
        matches = cv2.FlannBasedMatcher(
            {"algorithm": 1, "trees": 5}, {"checks": 96}
        ).knnMatch(des, desc, k=2)
        good = [a for a, b in matches if a.distance < 0.86 * b.distance]
        if len(good) < 12:
            continue
        uv = key[[a.queryIdx for a in good]]
        obj = xyz[[a.trainIdx for a in good]]
        est = pc.AbsolutePoseEstimationOptions()
        est.ransac.max_error = img.shape[1] * 0.006
        est.ransac.random_seed = 12
        p = pc.estimate_and_refine_absolute_pose(uv, obj, camera, est)
        if not p or p["num_inliers"] < 12:
            continue
        pose = p["cam_from_world"]
        cam = Camera(
            name,
            camera.calibration_matrix(),
            pose.rotation.matrix(),
            pose.inverse().translation,
        )
        err = np.linalg.norm(cam.project(obj) - uv, axis=1)[p["inlier_mask"]]
        if best is None or len(err) > best[0]:
            best = len(err), float(np.median(err)), g, cam
    if not best:
        raise ValueError(f"Unable to localize {name}")
    print("test pose", name, best[:3])
    return best


def calibrate(work, config):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    models, groups, clouds, centers, scales, R, offset, scale = load_groups(
        work, config
    )
    names = [name for group in groups for name in group]
    expected = {Path(p).stem for p in config["photos"]} | {
        f"v{i:04d}" for i in config["frames"]
    }
    if len(names) != len(set(names)) or set(names) != expected - set(config["holdout"]):
        raise ValueError(
            f"Check registration and split. Unregistered views: {expected - set(config['holdout']) - set(names)}"
        )
    t = triangulate(groups[0], config["top_tip"])
    b = R @ triangulate(groups[-1], config["bottom_center"]) * scale + offset
    z = unit(t - b)
    x = unit(np.cross(z, groups[0][config["reference_view"]].C))
    axes = np.stack([x, np.cross(z, x), z])
    center = (t + b) * 0.5
    print("top and bottom", axes @ (t - center), axes @ (b - center))
    cams = {}
    pointsets = []
    stats = {}

    def change(c, g):
        if g == 1:
            c = c.change(-R.T @ offset / scale, 1 / scale, R)
        return c.change(center, 1, axes)

    for g, group in enumerate(groups):
        for name, c in group.items():
            cams[name] = change(c, g)
        pts = clouds[g] if g == 0 else clouds[g] @ R.T * scale + offset
        pointsets.append((pts - center) @ axes.T)
    for name in config["holdout"]:
        n, err, g, c = localize(work, models, centers, scales, name)
        cams[name] = change(c, g)
        stats[name] = {"inliers": n, "median_px": err, "group": g}
    (work / "pnp.json").write_text(json.dumps(stats, indent=2))
    calibration = {
        "training_names": names,
        "points_per_pass": list(map(len, clouds)),
        "focal_by_source_px": {
            im.name.split("/")[0]: im.camera.focal_length
            for m in models
            for im in m.images.values()
        },
        "pass2_to_first": {
            "rotation": R.tolist(),
            "translation": offset.tolist(),
            "scale": scale,
        },
    }
    (work / "calibration.json").write_text(json.dumps(calibration, indent=2))
    np.savez(
        work / "scene.npz",
        xyz=np.vstack(pointsets),
        tip=axes @ (t - center),
        names=list(cams),
        K=[c.K for c in cams.values()],
        R=[c.R for c in cams.values()],
        C=[c.C for c in cams.values()],
    )


def scene(work):
    data = np.load(work / "scene.npz")
    cams = {
        str(n): Camera(str(n), k, r, c)
        for n, k, r, c in zip(data["names"], data["K"], data["R"], data["C"])
    }
    return cams, data["xyz"], data["tip"]
