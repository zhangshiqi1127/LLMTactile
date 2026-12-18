"""Multi-view silhouette fitting for long curved objects with two ends."""

import itertools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from orbit import color_model, mask_for, video_frames
from registration import Camera
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


def outline(mask):
    co = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not co:
        return np.empty((0, 2))
    return max(co, key=cv2.contourArea)[:, 0].astype(float) + 0.5


def span(edge):
    hull = cv2.convexHull(edge.astype("f"))[:, 0]
    d = cdist(hull, hull)
    i, j = np.unravel_index(d.argmax(), d.shape)
    return hull[i], hull[j], d[i, j]


def aspect(mask):
    co = outline(mask)
    if len(co) < 20:
        return 0.0
    return span(co)[-1] ** 2 / max(1, cv2.contourArea(co.astype("f")))


def foreground(im, model):
    base = mask_for(im, model)
    if "axis" not in model or cv2.countNonZero(base) < 0.01 * base.size:
        return base
    # Retain discoloured ends that may not share the dominant hue.
    a, b, L = span(outline(base))
    h, w = base.shape
    scale = min(1.0, 650 / L)
    sz = round(w * scale), round(h * scale)
    small = cv2.resize(im, sz, interpolation=cv2.INTER_AREA).astype("f")
    mask = cv2.resize(base, sz, interpolation=cv2.INTER_NEAREST)
    power = small @ np.array(model["axis"], "f")
    light = small.max(2)
    target = np.median(power[mask > 0])
    signal = power / (light + 20)
    y, x = np.ogrid[: sz[1], : sz[0]]
    along = (
        (x - a[0] * scale) * (b[0] - a[0]) + (y - a[1] * scale) * (b[1] - a[1])
    ) / (L * L * scale)
    ends = (along < 0.05) | (along > 0.95)
    interior = (power > max(14, 0.48 * target)) & (signal > 0.185)
    outer = ((power > max(9, 0.15 * target)) & (signal > 0.183)) | (
        light < 0.28 * np.median(light[mask > 0])
    )
    extend = (
        ends
        & outer
        & (cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3) < 0.109 * L * scale)
    )
    fg = interior | extend | ((mask > 0) & (signal > 0.21))
    fg = cv2.morphologyEx(
        fg.astype("uint8"), cv2.MORPH_CLOSE, cv2.getStructuringElement(2, (11, 11))
    )
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(2, (7, 7)))
    c = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not c:
        return base
    fg = cv2.drawContours(np.zeros_like(fg), [max(c, key=cv2.contourArea)], -1, 255, -1)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)


def resample(curve, t):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return np.column_stack([np.interp(t * s[-1], s, dim) for dim in curve.T])


def trace(mask, n=161):
    # Split the outline at its extremal pair, match the two rails in arc length.
    co = outline(mask)
    a, b, L = span(co)
    i, j = sorted(np.argmin(cdist(np.stack([a, b]), co), axis=1))
    t = np.linspace(0, 1, n)

    def smooth(line):
        p = resample(line, t)
        return gaussian_filter1d(p, 1, axis=0, mode="nearest")

    A = smooth(co[i : j + 1])
    B = smooth(np.vstack([co[j:], co[: i + 1]])[::-1])
    widths = np.linalg.norm(A - B, axis=1)
    if np.mean(widths[5:25]) > np.mean(widths[-25:-5]):
        A, B = A[::-1], B[::-1]
    mid = 0.5 * (A + B)
    x = mid[-1] - mid[0]
    x /= np.linalg.norm(x)
    y = np.array([-x[1], x[0]])
    if (mid - mid[0]).mean(0) @ y < 0:
        y = -y
    axes = np.stack([x, y], axis=1)
    origin = mid.mean(axis=0)
    A, B = [(v - origin) @ axes * (2 / L) for v in (A, B)]
    if np.mean(A[:, 1]) < np.mean(B[:, 1]):
        A, B = B, A
    return A, B


def initial(mask):
    a, b = trace(mask)
    # slide the two contour samples towards a cut perpendicular to the local tangent.
    t = np.linspace(0, 1, len(a))
    a0, b0 = a.copy(), b.copy()
    offset = np.zeros(len(t))
    for _ in range(14):
        m = (a + b) * 0.5
        tangent = np.gradient(gaussian_filter1d(m, 5, axis=0), axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        delta = ((a - b) * tangent).sum(1)
        offset = gaussian_filter1d(offset - delta * 0.1, 3) * 0.975
        offset[0] = offset[-1] = 0
        # Positive spacing of both rails prevents foldovers.
        dt = np.diff(offset).clip(-0.7 / len(t), 0.7 / len(t))
        offset = np.r_[0, np.cumsum(dt - dt.mean())]
        a, b = resample(a0, t + offset), resample(b0, t - offset)
    mid = (a + b) * 0.5
    vec = (a - b) * 0.5
    r = np.linalg.norm(vec, axis=1)
    mid -= 0.5 * (mid.min(0) + mid.max(0))
    return np.c_[mid, np.zeros(len(mid)), vec, r]


def rings(profile, w):
    phase = np.arange(w) * (2 * np.pi / w)
    mid = profile[:, :3]
    v = np.c_[profile[:, 3:5], np.zeros(len(mid))]
    z = np.c_[np.zeros((len(mid), 2)), profile[:, 5]]
    return (
        mid[:, None, :]
        + v[:, None, :] * np.cos(phase)[None, :, None]
        - z[:, None, :] * np.sin(phase)[None, :, None]
    )


def seed(profiles):
    heights = np.array([np.ptp(p[:, 1]) for p in profiles])
    # High-bend views show the largest extent of a planar curve.
    selected = [p for p, h in zip(profiles, heights) if h >= 0.85 * heights.max()]
    q = np.median(selected, axis=0)
    q = gaussian_filter1d(q, 2.4, axis=0, mode="nearest")
    # Close the caps, with finite curvature rather than a pointy end.
    for order in (q, q[::-1]):
        for k in range(6):
            order[k, 3:] = order[6, 3:] * np.sqrt(k / 6)
            order[k, :3] = (
                order[0, :3] + (order[6, :3] - order[0, :3]) * (k / 6)
                if k
                else order[0, :3]
            )
    return q


def rot(a, b):
    c, s = np.cos(a), np.sin(a)
    return Rotation.from_rotvec([0, b, 0]).as_matrix() @ np.array(
        [[1, 0, 0], [0, -s, -c], [0, c, -s]]
    )


def roll(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def center_direction(pts):
    center = pts.mean(0)
    x, y = (pts - center).T
    theta = 0.5 * np.arctan2(2 * x @ y, x @ x - y @ y)
    return center, theta


def contour_uv(p):
    # Outer boundary of the projected mesh including self occlusion. Draw
    # adjacent pairs as locally convex slices in an auxiliary raster.
    from mesh import raster

    rows, w = p.shape[:2]
    faces, uv = slice_table(rows, w)
    depth, coords = raster(p.reshape(-1, 3), faces, faces, uv, 320, 320, True)
    mask = (depth < 1e4).astype("uint8")
    co = outline(mask)
    if not len(co):
        return co, co, mask
    u, v = co.astype(int).T
    return co, coords[v, u], mask


@lru_cache(None)
def slice_table(rows, w):
    xy = np.arange(rows * w).reshape(rows, w)
    a = xy[:-1].ravel()
    b = np.roll(xy, -1, axis=1)[:-1].ravel()
    faces = np.vstack((np.c_[a, a + w, b + w], np.c_[a, b + w, b]))
    # Interpolate only the longitudinal index. Phase is matched within each ring.
    return faces, np.column_stack(
        [np.repeat(np.arange(rows), w), np.zeros(rows * w)]
    ).astype("f")


@dataclass
class Target:
    key: str
    mask: np.ndarray
    edge: np.ndarray
    normal: np.ndarray
    tree: cKDTree
    f: float
    center: np.ndarray
    scale: float
    angle: float

    @classmethod
    def create(cls, key, mask):
        co = outline(mask)
        c, angle = center_direction(co)
        length = span(co)[2]
        scale = 246 / length
        f = scale * max(mask.shape) * (1.42 if key.startswith("p") else 0.94)
        mask = cv2.warpAffine(
            mask, np.c_[np.eye(2) * scale, 160 - c * scale], (320, 320), flags=0
        )
        e = outline(mask)
        edge = gaussian_filter1d(e, 1.6, axis=0, mode="wrap")
        v = gaussian_filter1d(e, 3, order=1, axis=0, mode="wrap")
        n = (
            v[:, ::-1]
            * [-1, 1]
            / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-5)
        )
        return cls(
            key, (mask > 0).astype("uint8"), edge, n, cKDTree(edge), f, c, scale, angle
        )

    def camera(self, R, t):
        f = self.f / self.scale
        K = np.diag([f, f, 1])
        K[:2, 2] = self.center
        return Camera(self.key, K, R, -R.T @ t)


def project(points, R, t, f):
    q = points @ R.T + t
    q[..., :2] = 160 + f * q[..., :2] / q[..., 2:]
    return q


def starts(target, profile):
    # Match image roll and zoom to candidate views on both sides of the curve.
    pts = rings(profile[::5], 14)
    candidates = []
    for el in np.arange(-180, 180, 15):
        for yaw in [-30, -15, 0, 15, 30]:
            R = rot(*np.deg2rad([el, yaw]))
            t = np.array([0.0, 0.0, target.f / 123])
            xy = project(pts, R, t, target.f)[..., :2]
            _, theta = center_direction(xy.reshape(-1, 2))
            extent = np.ptp(xy @ np.array([np.cos(theta), np.sin(theta)]))
            t[2] *= np.clip(extent / 246, 0.77, 1.1)
            R = roll(target.angle - theta) @ R
            xy = project(pts, R, t, target.f)[..., :2]
            # Centre the projected range along its major axis.
            align = roll(target.angle)[:2, :2]
            s = (xy - 160) @ align
            delta = (s.max((0, 1)) + s.min((0, 1))) * 0.5
            obs = (target.edge - 160) @ align
            goal = (obs.max(0) + obs.min(0)) * 0.5
            for sign in [1, -1]:
                off = align @ (goal - sign * delta) * t[2] / target.f
                tr = np.r_[off, t[2]]
                r = R if sign == 1 else roll(np.pi) @ R
                mask = contour_uv(project(pts, r, tr, target.f))[-1]
                iou = (mask & target.mask).sum() / (mask | target.mask).sum()
                candidates.append((iou, r, tr))
    best = []
    for s, R, t in sorted(candidates, key=lambda v: -v[0]):
        if all(np.trace(R @ r.T) < 2.84 for _, r, _ in best):
            best.append((s, R, t))
            if len(best) == 4:
                break
    return best


def correspond(target, pts, R, t):
    q = project(pts, R, t, target.f)
    co, uv, mask = contour_uv(q)
    if len(co) < 15:
        raise ValueError("Sweep fell outside camera")
    # Associate visible boundary samples with model points.
    # Keep the visible depth when multiple layers project to a similar pixel.
    i = np.rint(uv[:, 0]).astype(int).clip(0, len(pts) - 1)
    sub = ((q[i, :, :2] - co[:, None, :]) ** 2).sum(2)
    j = sub.argmin(1)
    src = q[i, j, :2]
    _, index = target.tree.query(src)
    n = target.normal[index]
    residual = np.sum((target.edge[index] - src) * n, axis=1)
    x = pts[i, j] @ R.T
    deriv = (
        np.c_[n, -((src - 160) * n).sum(1) / target.f] * target.f / (x[:, 2:] + t[2])
    )
    jac = np.c_[np.cross(x, deriv), deriv]
    iou = (mask & target.mask).sum() / (mask | target.mask).sum()
    return iou, jac, residual, i, j, deriv @ R


def register(target, profile, guess=None):
    pts = rings(profile[::2], 40)
    candidates = starts(target, profile) if guess is None else [guess]
    best = (-1, None, None)
    for _, R, t in candidates:
        for it in range(14):
            iou, jac, e, *_ = correspond(target, pts, R, t)
            if iou > best[0]:
                best = iou, R, t
            w = (1 + (e / max(2, 12 * 0.8**it)) ** 2) ** (-0.5)
            mat = jac.T @ (jac * w[:, None])
            damp = np.diag([140, 140, 120, 150, 150, 25])
            d = np.linalg.solve(mat + damp, jac.T @ (e * w))
            R = Rotation.from_rotvec(d[:3].clip(-0.13, 0.13)).as_matrix() @ R
            t = t + d[3:].clip(-0.23, 0.23)
            if np.linalg.norm(d) < 0.0005:
                break
    return best


def solve_surface(work, targets, poses, original):
    """Joint Gauss-Newton refinement of rigid cameras and spline sections.

    Linearize visible outline errors along measured image normals. Eliminate
    the per-view rotations/translations before solving for the common curve.
    """
    from export import geometry_check
    from mesh import mesh
    from run import write
    from scipy.interpolate import BSpline

    k = 20
    knots = np.r_[np.zeros(3), np.linspace(0, 1, k - 2), np.ones(3)]
    basis = BSpline(knots, np.eye(k), 3)(np.linspace(0, 1, len(original)))
    width = 64
    model = original.copy()
    coeff = np.zeros((k, 5))

    def deform(control):
        d = basis @ control
        result = original.copy()
        result[:, :3] += d[:, :3]
        result[:, 3:5] *= 1 + d[:, 3:4] / 0.21
        result[:, 5] *= 1 + d[:, 4] / 0.21
        return result

    penalty = np.diff(np.eye(k), 2, axis=0)
    reg = np.kron(300**2 * np.eye(k) + 1100**2 * (penalty.T @ penalty), np.eye(5))
    history = []
    best = -1.0
    for it in range(11):
        pts = rings(model, width)
        mm = reg.copy()
        rhs = -reg @ coeff.ravel()
        blocks = {}
        scores = []
        for key, target in targets.items():
            _, R, t = poses[key]
            score, jac, e, i, j, g = correspond(target, pts, R, t)
            scores.append(score)
            cs = np.cos(2 * np.pi * j / width)
            sn = np.sin(2 * np.pi * j / width)
            local = np.c_[
                g,
                cs * (g[:, :2] * original[i, 3:5]).sum(1) / 0.21,
                -sn * g[:, 2] * original[i, 5] / 0.21,
            ]
            J = (basis[i, :, None] * local[:, None, :]).reshape(len(e), -1)
            weight = (1 + (e / max(1.55, 4 * 0.8**it)) ** 2) ** (-0.55)
            if key.startswith("p"):
                weight *= 3.0
            wj = jac.T * weight
            A = wj @ jac + np.diag([550, 550, 230, 250, 250, 120])
            C = wj @ J
            b = wj @ e
            G = np.linalg.solve(A, C)
            u = np.linalg.solve(A, b)
            blocks[key] = (u, G, score)
            mm += J.T @ (J * weight[:, None]) - C.T @ G
            rhs += J.T @ (weight * e) - C.T @ u
        mean = float(np.mean(scores))
        history.append({"iteration": it, "training_iou": mean})
        if mean > best:
            try:
                geometry_check(mesh(model, None, stem=False)[0])
            except ValueError:
                if best < 0:
                    raise
                break
            best = mean
            solution = model.copy(), poses.copy(), it
        if it == 10:
            break
        delta = np.linalg.solve(mm, rhs)
        coeff += 0.68 * delta.reshape(k, 5)
        model = deform(coeff)
        for key, (u, G, score) in blocks.items():
            _, R, t = poses[key]
            d = 0.68 * (u - G @ delta)
            poses[key] = (score, Rotation.from_rotvec(d[:3]).as_matrix() @ R, t + d[3:])
    result, final, chosen = solution
    print(
        f"训练轮廓 IoU {history[0]['training_iou']:.2%} → {best:.2%}，选择第 {chosen} 轮"
    )
    write(work / "trace.json", {"chosen": chosen, "history": history})
    return result, final


def select_views(poses, count):
    chosen = [key for key in poses if key.startswith("p")]
    candidates = [key for key in poses if key.startswith("v")]
    while candidates and len(chosen) < count:

        def gain(key):
            r = poses[key][1][2]
            return min(1 - r @ poses[k][1][2] for k in chosen) * poses[key][0] ** 3

        best = max(candidates, key=gain)
        if gain(best) < 0.008:
            break
        chosen.append(best)
        candidates.remove(best)
    return chosen


def complete(mask):
    h, w = mask.shape
    x, y, a, b = cv2.boundingRect(mask)
    return (
        min(x, y, w - a - x, h - b - y) > 3
        and max(a, b) > 0.24 * max(h, w)
        and aspect(mask) > 2.5
    )


def reconstruct_sweep(inputs, work, cfg):
    """Build a data-derived sweep without assuming the order of the stills."""
    from reconstruction import interpolate
    from run import write

    cv2.setNumThreads(1)

    def photo(file):
        return cv2.imread(str(inputs / file))

    model = color_model(photo(p) for p in cfg["photos"])
    video = inputs / cfg["video"]
    cap = cv2.VideoCapture(str(video))
    stride = max(
        6,
        round(cap.get(cv2.CAP_PROP_FPS) / 3),
        round(cap.get(cv2.CAP_PROP_FRAME_COUNT) / 145),
    )
    cap.release()
    stride += stride % 2
    (work / "masks").mkdir()
    (work / "rgb").mkdir()
    targets = {}

    def save(k, img, m):
        for subdir, data in [("masks", m), ("rgb", img)]:
            if not cv2.imwrite(str(work / subdir / (k + ".png")), data):
                raise OSError(k)

    def capture(item):
        k, img = item
        m = foreground(img, model)
        if not complete(m):
            return
        target = Target.create(k, m)
        save(k, img, m)
        return target

    profiles = []
    for i, p in enumerate(cfg["photos"], 1):
        img = photo(p)
        key = f"p{i}"
        mask = foreground(img, model)
        if complete(mask):
            save(key, img, mask)
            profiles.append(initial(mask))
            targets[key] = Target.create(key, mask)
    if not profiles:
        raise ValueError("至少需要一张物体完整入镜、与背景分离的长条物体照片。")
    profile = seed(profiles)
    sampled = 0
    with ThreadPoolExecutor(5) as pool:
        stream = video_frames(video, stride)
        while chunk := list(itertools.islice(stream, 10)):
            sampled += len(chunk)
            for target in pool.map(capture, chunk):
                if target is not None:
                    targets[target.key] = target
    poses = {}
    for key, target in targets.items():
        q = register(target, profile)
        if q[0] > 0.84:
            poses[key] = q
    targets = {key: targets[key] for key in poses}
    stills = [k for k in targets if k.startswith("p")]
    frames = [k for k in targets if k.startswith("v")]
    if not stills or len(frames) < 4:
        raise ValueError(
            "可对齐的完整视角不足。请补充俯视照片和物体完整入镜的侧面视频。"
        )
    print(
        f"配准 {len(stills)}/{len(cfg['photos'])} 张照片、{len(frames)}/{sampled} 个视频采样视角"
    )
    # Reserve frames at +1. Only use +0 and +2 to estimate poses.
    starts = [
        block[len(block) // 2] for block in np.array_split(frames, min(8, len(frames)))
    ]
    pairs = {
        f"v{int(k[1:]) + 1:04d}": (str(k), f"v{int(k[1:]) + 2:04d}") for k in starts
    }
    wanted = set(pairs) | {b for a, b in pairs.values()}
    endpoints = {}
    for key, img in video_frames(video, 1):
        if key not in wanted:
            continue
        m = foreground(img, model)
        save(key, img, m)
        if key not in pairs and complete(m):
            endpoints[key] = Target.create(key, m)
    pairs = {k: (a, b) for k, (a, b) in pairs.items() if b in endpoints}
    if not pairs:
        raise ValueError("没有合适的相邻帧用于检查。")
    print("[2/4] 联合优化中心线、截面与相机")
    result, final = solve_surface(work, targets, poses, profile)
    cams = {key: targets[key].camera(R, t) for key, (_, R, t) in final.items()}
    interpolation = {}
    for key, (a, b) in pairs.items():
        score, R, t = register(endpoints[b], result, final[a])
        if score < 0.82:
            continue
        cams[key] = interpolate(cams[a], endpoints[b].camera(R, t), 0.5, key)
        interpolation[key] = [a, b]
    if not interpolation:
        raise ValueError("没有连续可配准的帧对。")
    cfg.update(
        geometry="sweep",
        camera_method="silhouette",
        holdout=list(interpolation),
        texture_views=select_views(final, len(stills) + 9),
    )
    # Diversity about the longitudinal axis, independent of view polarity.
    dirs = np.array([c.R[2, 1:] for k, c in cams.items() if k in targets])
    eig = np.linalg.eigvalsh(dirs.T @ dirs)
    cal = {
        "view_span": float(np.sqrt(eig[0] / max(eig[1], 1e-8))),
        "training_names": list(targets),
        "step": 2,
        "model": model,
        "camera_method": "silhouette",
        "sample_stride": stride,
        "sampled_video_count": sampled,
        "interpolation": interpolation,
        "alignment": None,
        "photo_matches": {k: {"training_iou": final[k][0]} for k in stills},
        "excluded_photos": [
            f"p{i}" for i in range(1, len(cfg["photos"]) + 1) if f"p{i}" not in stills
        ],
    }
    write(work / "calibration.json", cal)
    np.savez(work / "fit.npz", direct=profile, optimized=result)
    np.savez(
        work / "scene.npz",
        names=list(cams),
        K=[c.K for c in cams.values()],
        R=[c.R for c in cams.values()],
        C=[c.C for c in cams.values()],
        xyz=np.empty((0, 3)),
        tip=np.zeros(3),
    )
