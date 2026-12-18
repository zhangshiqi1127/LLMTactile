"""Mask-based representation selection, without object labels or scale hints."""

import cv2
import numpy as np
from orbit import color_model, mask_for
from sweep import aspect, outline, span


def silhouette(im, model):
    """Retain interior background regions on a contrasting, plain backdrop."""
    h, w = im.shape[:2]
    scale = min(1, 800 / max(h, w))
    small = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pix = small.astype("f")
    border = np.concatenate([pix[0], pix[-1], pix[:, 0], pix[:, -1]])
    bg = np.median(border, axis=0)
    noise = np.percentile(np.max(abs(border - bg), axis=1), 85)
    if noise < 40:
        fg = np.max(abs(pix - bg), axis=2) > max(22, noise * 1.5)
    elif "axis" in model:
        power = pix @ np.array(model["axis"], "f")
        fg = (power > max(19, 0.4 * np.percentile(power, 97))) & (
            power > 0.16 * (pix.max(2) + 35)
        )
    else:
        return mask_for(im, model)
    k = max(3, round(min(small.shape[:2]) * 0.004) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    arr = cv2.morphologyEx(fg.astype("uint8"), cv2.MORPH_CLOSE, kernel)
    arr = cv2.morphologyEx(arr, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(arr)
    if count <= 1:
        return np.zeros((h, w), "uint8")
    idx = 1 + stats[1:, -1].argmax()
    mask = (labels == idx).astype("uint8") * 255
    # Suppress pinholes from texture and highlights, keep macroscopic cavities.
    co, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for j, c in enumerate(co):
        if tree[0, j, 3] >= 0 and cv2.contourArea(c) < 0.008 * stats[idx, -1]:
            cv2.drawContours(mask, co, j, 255, -1)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def complex_outline(mask):
    co, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not co:
        return False
    outer = max(co, key=cv2.contourArea)
    if cv2.contourArea(outer) < mask.size * 0.02:
        return False
    if any(
        tree[0, j, 3] >= 0 and cv2.contourArea(c) > 0.019 * cv2.contourArea(outer)
        for j, c in enumerate(co)
    ):
        return True
    if len(outer) < 5:
        return False
    hull = cv2.convexHull(outer, returnPoints=False)
    defects = cv2.convexityDefects(outer, hull)
    return (
        defects is not None
        and np.sum(defects.reshape(-1, 4)[:, 3] > 256 * 0.103 * span(outline(mask))[2])
        >= 2
    )


def identify(inputs, photos):
    sample = []
    for p in photos[:12]:
        im = cv2.imread(str(inputs / p))
        if im is None:
            raise ValueError("照片解码失败，请使用 JPEG 或 PNG。")
        size = min(1.0, 900 / max(im.shape[:2]))
        sample.append(
            cv2.resize(im, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
        )
    model = color_model(sample)
    ratios = []
    complex_count = 0
    for im in sample:
        mask = silhouette(im, model)
        if complex_outline(mask):
            complex_count += 1
        ratio = aspect(mask_for(im, model))
        if ratio > 0:
            ratios.append(ratio)
    ratio = float(np.median(ratios)) if ratios else 0.0
    if complex_count >= min(2, len(sample)):
        method = "hull"
    elif ratio >= 2.55:
        method = "sweep"
    else:
        method = "radial"
    return {
        "suggested": method,
        "median_span2_area": ratio,
        "complex_views": complex_count,
        "sample_size": len(sample),
    }
