"""Three-axis initialization and texture registration for oblong captures.

Track coordinates live on an ellipse-normalized sphere. A rotation linking two
tracks is accepted only with distributed matches on multiple independent pairs.
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product

import cv2
import numpy as np
from orbit import features, lift, metric, relative_pose, video_frames
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation


def principal(group):
    usable = [f for f in group if 0.96 < f.visible < 1.025 and f.quality > 0.45]
    if len(usable) < 12:
        return
    radii, axes = np.linalg.eigh(metric(usable))
    # Two distinguishable horizontal axes. In the near-circular limit
    # any angle is equally plausible, so keep the ordinary orbit estimator.
    if radii[2] < 1.15 * radii[1] or abs(axes[2, 2]) > 0.6:
        return
    x = axes[:, 2].copy()
    x *= 1 if x[np.argmax(abs(x[:2]))] >= 0 else -1
    z = axes[:, 0].copy()
    if abs(z[2]) < 0.58:
        return
    if z[2] > 0:
        z *= -1
    return radii[::-1], np.stack([x, np.cross(z, x), z])


def samples(group, count):
    usable = [f for f in group if 0.88 < f.visible < 1.024 and f.quality > 0.6]
    if not usable:
        return []
    idx = np.linspace(0, len(usable) - 1, min(len(usable), count)).round().astype(int)
    return [usable[i] for i in idx]


def link(a, b, descriptors, pool):
    def match(pair):
        left, right = pair
        result = relative_pose(left, right, descriptors)
        if result is None:
            return
        n, spread, _, R = result
        if n >= 20 and spread > 45:
            return n, left.key, right.key, left.R.T @ R.T @ right.R

    links = [r for r in pool.map(match, product(a, b)) if r]
    if not links:
        return
    best = max(links, key=lambda r: r[0])
    consistent = [item for item in links if np.sum(item[3] * best[3]) > 2.98]
    if best[0] < 38 or len(consistent) < 2:
        return
    R = (
        Rotation.from_matrix(np.stack([m[3] for m in consistent]))
        .mean(weights=[m[0] for m in consistent])
        .as_matrix()
    )
    return R, {"pair": list(best[1:3]), "inliers": best[0], "support": len(consistent)}


def initialize(passes, groups, photos, single_pass):
    if not photos:
        return
    spans = [np.linalg.cond(f.axes) for f in photos]
    if np.percentile(spans, 75) < 1.25:
        return
    estimates = [principal(g) for g in passes]
    if any(e is None for e in estimates):
        return
    # Avoid changing older nearly round captures based on one noisy track.
    if len(estimates) > 1 and np.ptp([e[0] for e in estimates], axis=0).max() > 0.15:
        return
    main = {g[0].key for g in passes}
    other = (
        []
        if single_pass
        else [g for g in groups if g[0].key not in main and len(g) >= 24][:3]
    )
    sections = [samples(g, 15) for g in passes]
    extras = [samples(g, 12) for g in other]
    joined = []
    with ThreadPoolExecutor(6) as pool:
        frames = list(chain.from_iterable(sections + extras))
        descriptors = dict(zip([f.key for f in frames], pool.map(features, frames)))
        for g, subset in zip(other, extras):
            if len(subset) < 8:
                continue
            options = []
            for i, section in enumerate(sections):
                result = link(section, subset, descriptors, pool)
                if result:
                    options.append((i, *result))
            if not options:
                continue
            idx, rot, record = max(options, key=lambda item: item[2]["inliers"])
            for f in g:
                f.R = f.R @ rot.T
            joined.append((idx, g, record))
    axes = []
    for i, g in enumerate(passes):
        merged = g + [f for j, track, _ in joined if j == i for f in track]
        radii, basis = principal(merged) or estimates[i]
        if i:
            basis = np.diag([1, -1, -1]) @ basis
        for f in merged:
            f.R = f.R @ basis.T
        axes.append(radii)
    radii = np.mean(axes, axis=0)
    return radii, [g for _, g, _ in joined], [record for _, _, record in joined]


def crop(im, frame):
    # Match phone stills and compressed video at a common sampling scale.
    scale = min(1.0, 260 / np.linalg.eigvalsh(frame.axes).min())
    if scale < 1:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    A = frame.axes / 200
    affine = np.c_[A, frame.center - A @ [200, 200]] * scale
    tile = cv2.warpAffine(
        im, affine, (400, 400), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    grey = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype("f")
    local = cv2.GaussianBlur(grey, (0, 0), 10)
    response = (local - cv2.GaussianBlur(grey, (0, 0), 2)) / (local + 10)
    y, x = np.where(maximum_filter(response, 13) == response)
    keep = (x - 200) ** 2 + (y - 200) ** 2 < 188**2
    x, y = x[keep], y[keep]
    ids = response[y, x].argsort()[::-1][:14]
    rays = lift(np.c_[x[ids], y[ids]] + 24, frame.depth_ratio)
    base = cv2.GaussianBlur(grey, (0, 0), 9)
    hi = cv2.GaussianBlur(grey, (0, 0), 3) - base
    image = np.clip(
        hi / (0.012 * base + 1.1 * cv2.GaussianBlur(abs(hi), (0, 0), 9) + 0.1), -3, 3
    )
    return rays, image


def candidates(x, y):
    """Two spots with similar angular separation define a tentative rotation."""
    i, j = np.triu_indices(len(x), 1)
    u, v = np.where(~np.eye(len(y), dtype=bool))
    A = (x[i] * x[j]).sum(1)
    B = (y[u] * y[v]).sum(1)
    s, t = np.where((abs(A[:, None] - B) < 0.055) & (A[:, None] < 0.90))

    def axes(pts, a, b):
        p, q = pts[a] + pts[b], pts[a] - pts[b]
        p /= np.linalg.norm(p, axis=1)[:, None]
        q /= np.linalg.norm(q, axis=1)[:, None]
        return np.stack([p, q, np.cross(p, q)], 1)

    return axes(y, u[t], v[t]).transpose(0, 2, 1) @ axes(x, i[s], j[s])


def recover(photo, observation, refs, radii, pool):
    x, im = observation
    # Sample a reproducible set of interior pixels for photometric verification.
    p = np.stack(np.meshgrid(np.arange(400), np.arange(400)), 2).reshape(-1, 2)
    p = p[np.linalg.norm(p - 200, axis=1) < 182][::10]
    p = p[np.random.default_rng(0).choice(len(p), 2000, replace=False)]
    rays = lift(p + 24, photo.depth_ratio).astype("f")
    values = im[p[:, 1], p[:, 0]]

    def check(item):
        frame, y, image = item
        R = candidates(x, y)
        U = R.transpose(0, 2, 1) @ frame.R
        # Reject orientations inconsistent with the observed ellipse.
        a = photo.axes @ U[:, :2] / radii
        gram = a @ a.transpose(0, 2, 1)
        ok = 4 * np.linalg.det(gram) > 0.984 * np.trace(gram, axis1=1, axis2=2) ** 2
        R, U = R[ok], U[ok]
        if not len(R):
            return []
        z = frame.depth_ratio
        scores = []
        for j in range(0, len(R), 128):
            q = rays @ R[j : j + 128].astype("f").transpose(0, 2, 1)
            uv = 200 + q[:, :, :2] * (
                np.float32(200 * np.sqrt(1 - z * z)) / (1 + z * q[:, :, 2:])
            )
            visible = q[:, :, 2] < -0.42
            tex = cv2.remap(image, uv, None, cv2.INTER_LINEAR)
            corr = (tex * values * visible).sum(1) / np.sqrt(
                ((tex**2 * visible).sum(1) + 40) * ((values**2 * visible).sum(1) + 40)
            )
            scores.append(corr)
        s = np.concatenate(scores)
        return [(float(s[i]), frame.key, U[i]) for i in s.argsort()[-5:] if s[i] > 0.08]

    pairs = sorted(chain.from_iterable(pool.map(check, refs)), key=lambda r: -r[0])
    if not pairs:
        return
    matrices = np.stack([p[2] for p in pairs])
    best = 0
    for _, _, matrix in pairs:
        group = {}
        for i in np.where((matrices * matrix).sum((1, 2)) > 2.98)[0]:
            group.setdefault(pairs[i][1], pairs[i])
        if len(group) < 3:
            continue
        support = list(group.values())
        weights = np.array([r[0] for r in support])
        score = np.sum(weights**2)
        if weights[0] < 0.12 or weights[:3].mean() < 0.106 or score <= best:
            continue
        best = score
        chosen = support
    if best == 0:
        return
    photo.R = (
        Rotation.from_matrix(np.stack([p[2] for p in chosen]))
        .mean(weights=[p[0] ** 2 for p in chosen])
        .as_matrix()
    )
    return {
        "method": "spot_consensus",
        "ref": chosen[0][1],
        "support": [p[1] for p in chosen],
        "correlations": [round(p[0], 4) for p in chosen],
    }


def complete_stills(photos, matched, groups, radii, read, video, step):
    missing = [f for f in photos if f.key not in matched]
    if not missing:
        return
    table = {
        f.key: f
        for g in groups
        for f in g[::5]
        if f.visible > 0.79 and f.quality > 0.45
    }
    refs = [
        (table[k], *crop(im, table[k]))
        for k, im in video_frames(video, step)
        if k in table
    ]
    with ThreadPoolExecutor(5) as pool:
        for f in missing:
            result = recover(f, crop(read(f), f), refs, radii, pool)
            if result:
                matched[f.key] = result
