"""Centred component proposals from local chromaticity, contrast and boundaries."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Region:
    mask: np.ndarray
    score: float
    source: str
    color: np.ndarray
    center: np.ndarray
    span: float
    ratio: float
    circularity: float
    solidity: float


def resize(im, side):
    scale = side / max(im.shape[:2])
    return cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def candidates(image):
    im = resize(image, 360)
    h, w = im.shape[:2]
    smooth = cv2.GaussianBlur(im, (5, 5), 1.05)
    pix = smooth.astype("f")
    light = pix.mean(2)
    chroma = (pix - light[:, :, None]) / (light[:, :, None] + 38)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = np.maximum.reduce([cv2.Canny(c, 17, 42) for c in cv2.split(smooth)])
    gradient = np.maximum.reduce(
        [cv2.morphologyEx(c, cv2.MORPH_GRADIENT, kernel) for c in cv2.split(smooth)]
    )

    def hypotheses():
        for k in [5, 11]:
            yield (
                "edge",
                cv2.morphologyEx(
                    edges,
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
                ),
            )
        for threshold in [0.74, 1.27]:
            yield (
                "tone",
                (
                    light < np.median(light) * threshold
                    if threshold < 1
                    else light > np.median(light) * threshold
                ),
            )
        for j, x in enumerate(
            [chroma[:, :, 0] - chroma[:, :, 2], chroma[:, :, 1] - chroma[:, :, 2]]
        ):
            for t in [-0.24, -0.12, -0.052, 0.012, 0.085]:
                yield f"ch{j}/{t}", x < t if t < -0.015 else x > t
        yield "neutral", np.ptp(chroma, 2) < 0.06
        center = chroma[h * 2 // 5 : h * 3 // 5, w * 2 // 5 : w * 3 // 5].reshape(-1, 3)
        target = np.median(center, 0)
        delta = np.linalg.norm(chroma - target, axis=2)
        for t in [0.052, 0.125]:
            yield f"seed/{t}", delta < t

    items = []
    for source, fg in hypotheses():
        fg = fg.astype("uint8")
        if source != "edge":
            fg = cv2.morphologyEx(
                cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel
            )
        for contour in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[
            0
        ]:
            x, y, a, b = cv2.boundingRect(contour)
            if min(x, y, w - x - a, h - y - b) < 3 or min(a, b) < 16:
                continue
            area = cv2.contourArea(contour)
            if not 0.013 * h * w < area < 0.62 * h * w:
                continue
            rect = cv2.minAreaRect(contour)
            center = np.array(rect[0]) / [w, h]
            off = np.linalg.norm(center - 0.5)
            if off > 0.31:
                continue
            span = max(rect[1])
            ratio = min(rect[1]) / span
            solid = area / cv2.contourArea(cv2.convexHull(contour))
            if solid < 0.68:
                continue
            circ = area / (np.pi * cv2.minEnclosingCircle(contour)[1] ** 2)
            mask = cv2.drawContours(np.zeros((h, w), "uint8"), [contour], 0, 255, -1)
            yx = contour[::2, 0, ::-1].T
            edge = gradient[tuple(yx)]
            strength = np.minimum(1, edge / 34).mean()
            score = (
                1.1 * strength
                + 1.6 * solid
                - 1.48 * off
                - 0.092 * abs(np.log(area / (0.17 * h * w)))
            )
            color = np.median(pix[::3, ::3][mask[::3, ::3] > 0], axis=0)
            items.append(
                Region(
                    mask, float(score), source, color, center, span, ratio, circ, solid
                )
            )
    result = []
    for reg in sorted(items, key=lambda x: -x.score):
        if any(overlap(reg.mask, other.mask) > 0.91 for other in result):
            continue
        result.append(reg)
        if len(result) >= 6:
            break
    return result


def overlap(a, b):
    return cv2.countNonZero(a & b) / max(1, cv2.countNonZero(a | b))
