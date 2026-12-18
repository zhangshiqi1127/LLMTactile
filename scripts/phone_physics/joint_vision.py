"""Local surface tracking in projected coordinates. Abstain on textureless views."""

from collections import defaultdict
import numpy as np
import cv2
from .assets import digest
from .motion import decode, source, project


def segment(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 51, 31), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] >= 130
    keep[0] = False
    return cv2.erode(keep[lab].astype("uint8"), np.ones((5, 5), np.uint8))


def matches(images, uv, radius):
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    masks = [segment(im) for im in images]
    yy, xx = np.indices(gray[0].shape)
    masks[0][(xx - uv[0, 0]) ** 2 + (yy - uv[0, 1]) ** 2 > radius**2] = 0
    p = cv2.goodFeaturesToTrack(gray[0], 140, 0.003, 3, mask=masks[0], blockSize=3)
    if p is None or len(p) < 5:
        return
    pts = [p.reshape(-1, 2)]
    for i, (first, second) in enumerate(zip(gray, gray[1:])):
        opts = dict(winSize=(11, 11), maxLevel=3)
        last = pts[-1]
        # Initialize at projected motion, then do an independent backward pass.
        init = (last + uv[i + 1] - uv[i]).astype("float32")
        q, ok, err = cv2.calcOpticalFlowPyrLK(
            first, second, last, init, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts
        )
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(second, first, q, None, **opts)
        good = (
            (ok[:, 0] > 0)
            & (ok2[:, 0] > 0)
            & (err[:, 0] < 14)
            & (np.linalg.norm(back - last, axis=1) < 0.95)
        )
        x, y = np.rint(q).astype(int).T
        good &= (
            masks[i + 1][y.clip(0, len(second) - 1), x.clip(0, second.shape[1] - 1)] > 0
        )
        if good.sum() < 5:
            return
        pts = [v[good] for v in pts] + [q[good]]
    return np.array(pts)


def classify(kind, d, frames):
    dt = np.diff(frames)
    v = d / dt[:, None]
    a, b = np.linalg.norm(v, axis=1)
    if kind == "onset":
        return bool(a < 0.85 and b >= max(1.0, 1.8 * a) and np.linalg.norm(d[1]) >= 2.5)
    return bool(
        min(a, b) > 0.68
        and np.dot(v[0], v[1]) > 0.65 * a * b
        and np.linalg.norm(d.sum(0)) >= 4
    )


def flow(kind, pts, uv, frames):
    motion = np.diff(pts, axis=0)
    err = np.linalg.norm(motion - np.median(motion, axis=1, keepdims=True), axis=2).max(
        0
    )
    keep = err <= 2.25
    if keep.sum() < 5 or keep.mean() < 0.60:
        return
    obj = np.median(motion[:, keep], axis=1)
    d = obj - np.diff(uv, axis=0)
    return dict(
        points=int(keep.sum()),
        scatter_px=float(np.median(err)),
        object_px=obj.tolist(),
        relative_px=d.tolist(),
        pass_motion=classify(kind, d, frames),
        object_only=classify(kind, obj, frames),
    )


def jacobian(x, cam):
    return project(x + np.eye(3) * 0.001, cam)[0] - project(x[None], cam)[0]


def transverse(pts, cam, world):
    """Apparent local transverse stretch excluding translation and in-plane rotation."""
    if pts is None or pts.shape[1] < 10:
        return
    scale = []
    directions = []
    for pair in world:
        J = jacobian(pair.mean(0), cam)
        axis = pair[0] - pair[1]
        tangent = axis @ J
        if np.linalg.norm(tangent) < 0.58 * np.linalg.norm(J, 2) * np.linalg.norm(axis):
            return
        vec = tangent[::-1] * [1, -1] / np.linalg.norm(tangent)
        scale.append(np.linalg.norm(J @ vec))
        directions.append(vec)
    mat, inliers = cv2.estimateAffine2D(*pts, ransacReprojThreshold=1.3)
    if mat is None:
        return
    mask = inliers.ravel() > 0
    if mask.sum() < 9 or mask.mean() < 0.7:
        return
    spread = np.ptp(pts[0, mask] @ directions[0])
    if (
        spread < 24
        or np.linalg.svd(pts[0, mask] - pts[0, mask].mean(0), compute_uv=False)[-1] < 12
    ):
        return
    mapped = mat[:, :2] @ directions[0]
    if mapped @ directions[1] < 0.96 * np.linalg.norm(mapped):
        return
    strain = float(np.linalg.norm(mapped) * scale[0] / scale[1] - 1)
    if not np.isfinite(strain) or abs(strain) > 0.22:
        return
    return dict(
        strain=strain,
        points=int(mask.sum()),
        span_px=float(spread),
        noise=max(0.015, 1.5 / float(spread)),
    )


def view(ev, images, cam, bias):
    world = np.array(ev["track"])
    squeeze = ev["kind"] == "squeeze"
    points = world.mean(1) if squeeze else world
    xy = project(points, cam)[0] + bias
    size = 210 if squeeze else 156
    center = xy.mean(0).round().astype(int)
    origin = center - size // 2
    if (origin < 0).any() or (origin + size > [640, 480]).any():
        return
    uv = xy - origin
    x, y = origin
    crops = [im[y : y + size, x : x + size] for im in images]
    pts = matches(crops, uv, 78 if squeeze else 48)
    if pts is None:
        return
    result = (
        transverse(pts[[0, -1]], cam, world[[0, -1]])
        if squeeze
        else flow(ev["kind"], pts, uv, ev["frames"])
    )
    if result is not None:
        result["uv"] = uv.tolist()
        result["size"] = size
        result["origin"] = origin.tolist()
        ev["views"][cam] = result


def fuse(ev):
    views = ev["views"]
    if ev["kind"] == "squeeze":
        if not views:
            return "unseen"
        strains = np.array([v["strain"] for v in views.values()])
        err = max(v["noise"] for v in views.values())
        if np.ptp(strains) > max(0.055, 2 * err):
            return "conflict"
        ev.update(
            strain=float(strains.mean()), noise=err * (1.5 if len(views) == 1 else 1)
        )
        return "paired" if len(views) > 1 else "single"
    if not ev["array"]:
        return "array"
    if not views:
        return "unseen"
    passing = sum(v["pass_motion"] for v in views.values())
    if not passing:
        return "motion"
    if len(views) > 1:
        # Test whether a common 3-D displacement could explain the two local flows.
        J = np.column_stack([jacobian(np.array(ev["track"][1]), c) for c in views])
        d = np.hstack([v["relative_px"] for v in views.values()])
        fit = np.linalg.lstsq(J.T, d.T, rcond=None)[0]
        ev["stereo_error_px"] = float(np.linalg.norm(d - fit.T @ J, axis=1).max())
        if ev["stereo_error_px"] > 2.25:
            return "conflict"
        v = fit[:, 1] if ev["kind"] == "onset" else fit.sum(1)
        ev["relative_mm"] = float(np.linalg.norm(v))
        ev["normal_fraction"] = float(
            abs(v @ ev["normal_world"]) / max(ev["relative_mm"], 1e-6)
        )
        if ev["normal_fraction"] > 0.70:
            return "compression"
        if passing == 2:
            return "paired"
    return "single"


def time_test(ev, paths):
    """Vary the FK projection only. Excludes full camera and sensor latency calibration."""
    outcome = []
    for path in paths:
        views = {}
        for cam, view in ev["views"].items():
            d = np.array(view["object_px"]) - np.diff(project(path, cam)[0], axis=0)
            views[cam] = dict(
                relative_px=d, pass_motion=classify(ev["kind"], d, ev["frames"])
            )
        outcome.append(fuse(dict(ev, views=views, track=path)))
    return outcome


def observe(s, events, bias, media=None):
    cv2.setNumThreads(1)
    ends = defaultdict(list)
    last = {}
    for ev in events:
        b = ev["frames"][-1]
        ends[b].append(ev)
        for k in ev["frames"]:
            last[k] = max(last.get(k, 0), b)
    thumbs = {}
    for cam in ("front", "left"):
        path = source(s.ep, cam)
        expected = s.summary.get("replay_video_sha256", {}).get(cam)
        if not expected or path is None:
            continue
        if digest(path) != expected:
            raise ValueError(f"{cam} 视频与源批次不符")
        if not events:
            continue
        cache = {}
        for k, img in decode(path, max(ends) + 1):
            if k in last:
                cache[k] = img
            for ev in ends.get(k, []):
                view(ev, [cache[i] for i in ev["frames"]], cam, bias[cam])
                if media is not None and ev.get("array", True):
                    track = np.array(ev["track"])
                    points = track.mean(1) if track.ndim == 3 else track
                    uv = project(points, cam)[0] + bias[cam]
                    origin = np.clip(
                        np.rint(uv.mean(0)).astype(int) - 100, 0, [440, 280]
                    )
                    x, y = origin
                    ids = [0, len(uv) // 2, len(uv) - 1]
                    strip = np.hstack(
                        [cache[ev["frames"][i]][y : y + 200, x : x + 200] for i in ids]
                    )
                    ok, jpg = cv2.imencode(
                        ".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 91]
                    )
                    if not ok:
                        raise OSError("无法生成实拍证据")
                    thumbs.setdefault(id(ev), {})[cam] = (
                        jpg,
                        (uv[ids] - origin).tolist(),
                    )
            cache = {i: v for i, v in cache.items() if last[i] > k}
    for ev in events:
        ev["status"] = fuse(ev)
        paths = ev.pop("_timing", None)
        if paths and ev["status"] in ("single", "paired"):
            ev["timing"] = time_test(ev, paths)
            ev["stable"] = all(v in ("single", "paired") for v in ev["timing"])
    if media is not None:
        media.mkdir(parents=True, exist_ok=True)
        seen = set()
        for ev in events:
            key = (ev["kind"], ev["status"])
            if id(ev) not in thumbs or (
                key in seen
                and ev["status"] not in ("paired", "single", "compression", "conflict")
                and ev["kind"] != "squeeze"
            ):
                continue
            seen.add(key)
            ev["images"] = {}
            for cam, (jpg, uv) in thumbs[id(ev)].items():
                file = media / (ev["id"] + "_" + cam + ".jpg")
                file.write_bytes(jpg.tobytes())
                ev["images"][cam] = dict(path="evidence/" + file.name, uv=uv)
