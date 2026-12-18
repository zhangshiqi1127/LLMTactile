"""Infer a restricted family from centred masks without tracking an orbit."""

import cv2
import numpy as np
from proposals import candidates, resize
from templates import Gallery, orientation


def largest(binary):
    contours = cv2.findContours(
        binary.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    mask = np.zeros(binary.shape, "uint8")
    if contours:
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], 0, 255, -1)
    return mask


def sheet_region(im, r):
    # Cast shadows have the correct hue but are much darker than the surface.
    rgb = im.astype("f")
    band = rgb.mean(2)
    tone = band[r.mask > 0]
    ref = np.percentile(tone, 81)
    gray = rgb.min(2)
    active = (band > 0.718 * ref) & (gray > 0.48 * np.percentile(gray[r.mask > 0], 78))
    mask = largest(
        cv2.morphologyEx(
            ((r.mask > 0) & active).astype("uint8"),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), "uint8"),
        )
    )
    if cv2.countNonZero(mask) < 0.52 * cv2.countNonZero(r.mask):
        return None
    return mask


def sample_gap(frames):
    # Short or variable-rate videos still need non-overlapping three-frame groups.
    ids = [int(k[1:]) for k in frames if k.startswith("v")]
    return max(3, min(60, (max(ids) - min(ids)) // 20)) if ids else 3


def scan(inputs, cfg):
    # Candidate selection consumes only the even training split.
    def read():
        for i, path in enumerate(cfg["photos"], 1):
            yield f"p{i}", cv2.imread(str(inputs / path))
        cap = cv2.VideoCapture(str(inputs / cfg["video"]))
        count = int(cap.get(7))
        step = max(4, 2 * round(count / 136))
        try:
            for i in range(count - 2):
                if not cap.grab():
                    break
                if i % step == 0:
                    yield f"v{i:04}", cap.retrieve()[1]
        finally:
            cap.release()

    frames = {}
    for k, im in read():
        if im is None:
            continue
        rr = candidates(im)
        if rr and rr[0].score >= 1.85:
            frames[k] = (resize(im, 360), rr[0])
    return frames


def outline(mask):
    contour = max(
        cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
    )
    poly = cv2.approxPolyDP(contour, 1.1, True).ravel()
    return np.round(poly * 300 / 360, 2).tolist()


def entry(k, mask, pose, weight, band=3):
    item = {
        "pose": np.round(pose, 3).tolist(),
        "outline": outline(mask),
        "weight": round(float(weight), 3),
        "band": band,
    }
    item["photo" if k[0] == "p" else "frame"] = int(k[1:])
    return item


def sheet_masks(frames):
    photo_colors = [r.color for k, (im, r) in frames.items() if k.startswith("p")]
    if not photo_colors:
        return {}

    def unit(c):
        x = c - c.mean()
        return x / max(1, np.linalg.norm(x))

    axis = unit(np.median(photo_colors, axis=0))
    masks = {}
    for k, (image, r) in frames.items():
        if r.score < 2.02 or r.solidity < 0.82:
            continue
        if (
            np.ptp(r.color) > 15
            and np.linalg.norm(axis) > 0.5
            and unit(r.color) @ axis < 0.91
        ):
            continue
        mask = sheet_region(image, r)
        if mask is not None:
            masks[k] = mask
    return masks


def ranked_sheet(frames, measure):
    masks = sheet_masks(frames)
    keys = list(masks)
    if len(keys) < 7 or not any(k.startswith("p") for k in keys):
        raise ValueError("缺少可匹配的薄片视角")
    rect = np.array(
        [sorted(cv2.minAreaRect(cv2.findNonZero(m))[1]) for m in masks.values()]
    )
    ratios = rect[:, 0] / rect[:, 1]
    if np.percentile(ratios, 12) > 0.52 or max(ratios) < 0.70:
        raise ValueError("缺少薄片的侧视或俯视证据")
    w, h = measure["width_mm"], measure["height_mm"]
    depth = measure.get("depth_mm") or round(float(w * np.percentile(ratios, 94)), 1)
    size = 2 * np.array([w, depth, h]) / max(w, h, depth)
    best = None
    for bend in [-0.45, 0.2, 0.4, 0.6, 0.8]:
        spec = {"family": "sheet", "bend": bend, "thickness": 0.11}
        bank = Gallery(size, spec)
        angles, scores = bank.match(list(masks.values()))
        merit = np.mean(scores.max(1)[ratios < 0.69])
        if best is None or merit > best[0]:
            best = (merit, spec, bank, angles, scores)
    merit, spec, bank, angles, scores = best
    ranked = []
    for key, angle, row, ratio in zip(keys, angles, scores, ratios):
        photo = key.startswith("p")
        prior = bank.angles[:, 1]
        idx = np.argmax(row + np.where(prior >= 0, 0.012 if photo else 0.001, 0))
        pose = bank.angles[idx].copy()
        pose[2] = (pose[2] + angle + 180) % 360 - 180
        ranked.append((key, pose, float(row[idx]), float(ratio), masks[key]))
    return spec, depth, ranked


def taper(mask):
    points = cv2.findNonZero(mask).reshape(-1, 2)
    angle = orientation(mask)
    coords = points @ cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2].T
    x, y = coords.T
    low, high = np.percentile(y, [0.5, 99.5])
    v = (y - low) / max(1, high - low)
    t = np.linspace(0.18, 0.82, 13)
    bands = [x[abs(v - u) < 0.027] for u in t]
    if any(len(b) < 2 for b in bands):
        return angle, 0, np.inf
    width = np.array([np.ptp(b) for b in bands])
    slope, offset = np.polyfit(t, width, 1)
    fit = slope * t + offset
    err = np.mean(abs(fit - width)) / max(1, width.mean())
    if slope > 0:
        angle += 180
    ratio = min(offset, offset + slope) / max(1, offset, offset + slope)
    return angle, ratio, err


def profile(image, r):
    x, y, w, h = cv2.boundingRect(r.mask)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype("f")
    polar = cv2.warpPolar(
        gray,
        (120, 480),
        (x + w * 0.5, y + h * 0.5),
        (w + h) * 0.275,
        cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS,
    )
    # A repetitive ridge pattern has a narrow angular frequency peak.
    power = np.abs(np.fft.rfft(polar[:, 56:103], axis=0)).mean(1)[11:44]
    freq = int(power.argmax()) + 11
    strength = power.max() / max(0.01, np.median(power))
    edge = np.abs(np.diff(cv2.GaussianBlur(polar, (3, 3), 0.65), axis=1))
    radius = (np.argmax(np.median(edge, axis=0)[83:101]) + 83.5) / 109
    return freq, float(strength), float(radius)


def unite(im, mask, mode):
    # Join a contrasting lip or lower body only if it contacts the main component.
    chips = im.astype("f")
    value = chips.mean(2)
    level = np.median(value[mask > 0])
    saturation = np.ptp(chips, axis=2) / (value + 38)
    if mode == "lip":
        select = (value > max(1.55 * level, level + 60)) & (saturation < 0.20)
    else:
        select = (value < level * 0.55) & (saturation > 0.255)
    _x, _y, w, h = cv2.boundingRect(mask)
    zone = cv2.dilate(mask, np.ones((9, 9), "uint8"))
    count, lab, stats, _ = cv2.connectedComponentsWithStats(select.astype("uint8"))
    added = mask.copy()
    for j in range(1, count):
        a, b, ww, hh, s = stats[j]
        if min(a, b, im.shape[1] - a - ww, im.shape[0] - b - hh) < 1:
            continue
        if s < 0.006 * w * h or s > w * h * 0.7 or max(ww, hh) > 1.36 * max(w, h):
            continue
        hit = lab == j
        if np.sum((zone > 0) & hit) < 0.04 * max(w, h):
            continue
        added[hit] = 255
    return largest(cv2.morphologyEx(added, cv2.MORPH_CLOSE, np.ones((7, 7), "uint8")))


def vessel_guide(frames, measure):
    # Require complementary views of a circular opening and tapered walls.
    top = []
    sides = []
    for k, (im, r) in frames.items():
        if not k.startswith("p") or r.score < 2.16:
            continue
        if r.circularity > 0.865 and r.ratio > 0.87:
            freq, s, aperture = profile(im, r)
            top.append((s, k, freq, aperture))
        elif r.ratio > 0.46 and r.solidity > 0.87:
            a, ratio, err = taper(r.mask)
            if 0.47 < ratio < 0.89 and err < 0.035:
                sides.append((k, ratio, a))
    if len(top) < 2 or not sides:
        raise ValueError("未同时检测到圆形端面和收窄的侧壁")
    top.sort(reverse=True)
    side_color = np.median([frames[k][1].color for k, _, _ in sides], 0)

    def distance(c):
        return np.linalg.norm(
            c / (c.mean() + 18) - side_color / (side_color.mean() + 18)
        )

    lid = max(top, key=lambda item: distance(frames[item[1]][1].color))
    peak, opening_key, freq, aperture = lid
    contrast = distance(frames[opening_key][1].color)
    if contrast < 0.145 or peak < 1.8:
        raise ValueError("缺少明确的开口内外材质差异及径向纹路")
    opening = np.clip(aperture, 0.79, 0.91)
    # The raw taper overestimates narrowing when the base is farther from the lens.
    # Combine with frontal disk estimates using the same nominal focal as init_pose.
    from outline_features import floor_disk

    aspect = measure["height_mm"] / measure["width_mm"]
    estimates = [opening * np.median([q[1] for q in sides])]
    for _, k, _, _ in top:
        im, r = frames[k]
        inside = k == opening_key
        disk = floor_disk(im, r.mask, inside)
        if disk is None:
            continue
        f = 1.25 * max(im.shape)
        correction = aspect * max(cv2.boundingRect(r.mask)[2:]) / f
        ratio = disk[2] * (1 + correction if inside else 1 - correction)
        if 0.45 * opening < ratio < 0.95 * opening:
            estimates.append(ratio)
    base = float(np.mean(estimates))
    spec = {
        "family": "vessel",
        "opening": round(float(opening), 4),
        "base": round(float(base), 4),
        "flutes": freq,
        "wall": 0.012,
    }
    width = measure["width_mm"]
    depth = measure.get("depth_mm") or width
    h = measure["height_mm"]
    size = 2 * np.array([width, depth, h]) / max(width, depth, h)
    bank = Gallery(size, spec)
    groups = {"inside": [], "base": [], "side": [], "oblique": [], "reverse": []}
    for k, (im, r) in frames.items():
        photo = k.startswith("p")
        if r.score < 2.05 or r.span < 0.37 * min(im.shape[:2]) or r.solidity < 0.87:
            continue
        same = distance(r.color) < 0.19
        if photo and k in {q[1] for q in top}:
            same = k != opening_key
        if r.circularity > 0.875 and r.ratio > 0.865:
            kind = "base" if same else "inside"
            mask = r.mask
            if not photo and not same and r.span < 0.53 * min(im.shape[:2]):
                continue
        elif same and r.ratio > 0.82 and r.circularity > 0.733:
            kind = "reverse"
            mask = r.mask
        elif same and 0.44 < r.ratio < 0.84:
            angle, ratio, err = taper(r.mask)
            if not 0.38 < ratio < 0.94 or err > 0.065:
                continue
            kind = "side"
            mask = unite(im, r.mask, "lip")
        elif not same and 0.42 < r.ratio < 0.85 and r.solidity > 0.952:
            kind = "oblique"
            mask = unite(im, r.mask, "body")
            if cv2.countNonZero(mask) < cv2.countNonZero(r.mask) * 1.08:
                continue
        else:
            continue
        angles, s = bank.match([mask])
        pose = bank.angles.copy()
        pose[:, 2] = (pose[:, 2] + angles[0] + 180) % 360 - 180
        lo, hi = {
            "inside": (57, 90),
            "base": (-90, -57),
            "side": (5, 20),
            "oblique": (28, 62),
            "reverse": (-55, -25),
        }[kind]
        ok = (pose[:, 1] >= lo) & (pose[:, 1] <= hi)
        if kind == "side":
            ok &= np.abs((pose[:, 2] - angle + 180) % 360 - 180) < 30
        if not np.any(ok):
            continue
        choice = np.argmax(s[0] * ok)
        score = s[0, choice]
        if score < 0.712:
            continue
        p = pose[choice]
        if kind in ("base", "inside") and abs(p[1]) >= 80:
            p[2] = 0
        groups[kind].append((k, mask, p, score, r.score))
    gap = sample_gap(frames)
    views = []
    texture = {}
    from outline_features import floor_hint

    for label, options in groups.items():
        photos = [q for q in options if q[0].startswith("p")]
        videos = sorted(
            [q for q in options if q[0].startswith("v")],
            key=lambda q: -q[3] - 0.08 * q[4],
        )
        chosen = photos.copy()
        for q in videos:
            if len(chosen) >= len(photos) + 2:
                break
            if all(
                abs(int(q[0][1:]) - int(v[0][1:])) > gap for v in chosen[len(photos) :]
            ):
                chosen.append(q)
        for i, (k, mask, pose, score, _) in enumerate(chosen):
            pose[0] = 360 * i / len(chosen) if label == "side" else 0
            weight = 1 if k.startswith("p") else 0.35
            if label == "reverse" or (label == "base" and not k.startswith("p")):
                weight = 0
            if weight:
                texture[k] = label
            item = entry(k, mask, pose, weight, 3)
            if label in ("inside", "base") and abs(pose[1]) >= 68:
                floor_hint(frames[k][0], mask, item, label == "inside", h / width)
            views.append(item)
    if not all(
        any(q[0].startswith("p") for q in groups[role])
        for role in ("inside", "side", "base")
    ):
        raise ValueError("需要能分辨开口、侧壁和底部的照片")
    return {
        "template": spec,
        "size_mm": {"depth": depth},
        "views": views,
        "flex": 0.33,
        "pitch": 0.56,
        "appearance": {"shell": texture},
        "notes": "检测到圆形端面和锥度。内腔、折纹和杯沿为拟合近似，壁厚及圆周绝对方位未实测。",
    }


def sheet_guide(frames, measure):
    spec, depth, ranked = ranked_sheet(frames, measure)
    photos = [r for r in ranked if r[0][0] == "p" and r[2] > 0.76]
    videos = [r for r in ranked if r[0][0] == "v" and r[2] > 0.752]
    if not photos or len(videos) < 5:
        raise ValueError("薄片的有效视角太少")
    # Begin with the most frontal still that fits the coarse surface.
    front = max(photos, key=lambda r: r[3] * r[2])
    if front[3] < 0.65:
        raise ValueError("缺少覆盖薄片表面的照片")
    from guided import prior
    from outline_features import Anchor

    body, _ = prior({"template": spec, "size_mm": {"depth": depth}}, measure)
    front[1][1] = abs(front[1][1])
    anchor = Anchor(body, front, frames[front[0]][0])
    marks = {}
    for k, pose, score, ratio, mask in photos + videos:
        if k == front[0]:
            continue
        estimate = anchor.locate(frames[k][0], mask)
        if estimate is not None:
            pose[:], marks[k] = estimate
    # Repeated views after a second flip can look like the other side.
    # Positive matches to the front disqualify them as sources for the back.
    backs = [q for q in videos if q[1][1] < -44 and q[0] not in marks and q[3] > 0.63]
    if not backs:
        raise ValueError("无法确认薄片背面的候选视角")
    back = max(backs, key=lambda r: r[2] + r[3] * 0.38 + frames[r[0]][1].score * 0.1)
    gap = sample_gap(frames)
    chosen = [back]
    # Prefer another confirmed front view if available.
    faces = [
        q
        for q in videos
        if q[0] in marks and q[3] > 0.77 and abs(int(q[0][1:]) - int(back[0][1:])) > gap
    ]
    if faces:
        chosen.append(max(faces, key=lambda q: q[2]))
    for lo, hi in [(0, 0.38), (0.38, 0.56), (0.56, 0.76), (0.76, 1.01)]:
        subset = [r for r in videos if lo <= r[3] < hi]
        for r in sorted(subset, key=lambda r: -r[2] - 0.03 * frames[r[0]][1].score):
            if sum(lo <= t[3] < hi for t in chosen) >= 2:
                break
            if all(abs(int(t[0][1:]) - int(r[0][1:])) > gap for t in chosen):
                chosen.append(r)
    if min(q[3] for q in chosen) > 0.46 or len(chosen) < 4:
        raise ValueError("无法获得薄片的多方向轮廓")
    views = []
    for k, pose, score, ratio, mask in photos + chosen:
        weight = (
            2.8
            if k == front[0]
            else (1.65 if k == back[0] else (0.16 if k[0] == "p" else 0))
        )
        item = entry(k, mask, pose, weight, 2)
        if k in marks:
            item["landmarks"] = marks[k]
        views.append(item)
    return {
        "template": spec,
        "size_mm": {"depth": depth},
        "views": views,
        "flex": 0.65,
        "pitch": 0.54,
        "appearance": {"sheet": [front[0], back[0]]},
        "notes": "按多视角轮廓拟合曲面薄片。总高包含弯曲。片厚、背面选择及两面相对方位为估计。",
    }


def propose(inputs, cfg):
    measure = cfg["measurements"]
    if not measure.get("width_mm") or not measure.get("height_mm"):
        raise ValueError("断续视角拟合需要估计宽和高")
    ratio = measure["height_mm"] / measure["width_mm"]
    if not 0.06 < ratio < 1.4:
        raise ValueError("宽高比在当前轮廓模型范围外")
    cv2.setNumThreads(2)
    frames = scan(inputs, cfg)
    if len(frames) < 8:
        raise ValueError("完整轮廓太少，建议让单个物体居中、边缘无遮挡")
    guide = (sheet_guide if ratio < 0.34 else vessel_guide)(frames, measure)
    if sum("frame" in v for v in guide["views"]) < 3:
        raise ValueError("有效候选不足三组")
    guide["auto_generated"] = True
    guide["candidate_count"] = len(frames)
    return guide
