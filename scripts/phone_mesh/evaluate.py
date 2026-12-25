"""Evaluate fixed cameras on reprojected surfaces; no pose adjustment on the contours."""

import cv2
import numpy as np
from mesh import project_mesh, sample_tex
from registration import Camera, unit


def edge(mask):
    out = mask & ~(
        cv2.erode(mask.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
    )
    out[:2] = out[-2:] = False
    out[:, :2] = out[:, -2:] = False
    return out


def metrics(rgb, observed, render, mask, valid=None):
    def chamfer(a, b):
        return float(
            cv2.distanceTransform((~b).astype("uint8"), cv2.DIST_L2, 5)[a].mean()
        )

    a, b = edge(observed), edge(mask)
    if not a.any() or not b.any():
        raise ValueError("没有可比较的投影边界，请检查分割与相机配准。")
    diameter = 2 * np.sqrt(observed.sum() / np.pi)
    e = (chamfer(a, b) + chamfer(b, a)) / 2
    if valid is None:
        valid = observed & mask
    inside = (
        cv2.distanceTransform(valid.astype("uint8"), cv2.DIST_L2, 5) > 0.045 * diameter
    )

    def highpass(img):
        grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype("f")
        return (
            cv2.GaussianBlur(grey, (0, 0), diameter * 0.003)
            - cv2.GaussianBlur(grey, (0, 0), diameter * 0.023)
        )[inside]

    # The eroded interior may disappear on thin structures. Use the
    # shared foreground there, and report undefined correlation as null.
    if inside.sum() < 16:
        inside = valid
    if not inside.any():
        raise ValueError("模型与观测无共同前景，请检查相机配准。")
    image_detail, model_detail = highpass(rgb), highpass(render)
    ncc = None
    if min(image_detail.std(), model_detail.std()) > 1e-5:
        ncc = float(np.corrcoef(image_detail, model_detail)[0, 1])
    return {
        "iou": float((observed & mask).sum() / (observed | mask).sum()),
        "boundary_pct": float(e / diameter * 100),
        "boundary_px": e,
        "texture_ncc": ncc,
        "rgb_mae": float(np.mean(abs(rgb[inside].astype(float) - render[inside]))),
    }


def view(data, tex, cam, shape):
    depth, uv = project_mesh(data, cam, *shape, with_uv=True)
    pred = depth < 1e4
    colors = sample_tex(tex[:, :, :3], uv)
    colors[~pred] = [243, 244, 242]
    return colors, pred


def evaluate(work, config, cams, variants):
    results = {k: {} for k in variants}
    for name in config["holdout"]:
        rgb = cv2.imread(str(work / f"rgb/{name}.png"))[:, :, ::-1].copy()
        observed = cv2.imread(str(work / f"masks/{name}.png"), 0) > 127
        renders = {
            label: view(data, tex, cams[name], observed.shape)
            for label, (data, tex) in variants.items()
        }
        common = np.logical_and.reduce([observed] + [m for r, m in renders.values()])
        for label, (render, mask) in renders.items():
            results[label][name] = metrics(rgb, observed, render, mask, common)
            cv2.imwrite(str(work / f"{name}_{label}.png"), render[:, :, ::-1])
    for name, r in results.items():
        results[name]["mean"] = {
            k: float(np.mean([view[k] for view in r.values()]))
            if all(view[k] is not None for view in r.values())
            else None
            for k in next(iter(r.values()))
        }
    return results


def look_at(azimuth, elevation, side):
    a, b = np.deg2rad([azimuth, elevation])
    direction = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    right = np.array([-np.sin(a), np.cos(a), 0])
    down = np.cross(-direction, right)
    k = np.array(
        [[3.45 * side, 0, 0.5 * side], [0, 3.45 * side, 0.5 * side], [0, 0, 1.0]]
    )
    return Camera(
        "preview",
        k,
        np.stack([right, down, -direction]),
        direction * 8.55 + [0, 0.075, 0],
    )


def studio(data, tex, azimuth, elevation, side=512, clay=False, material=None):
    cam = look_at(azimuth, elevation, side)
    # Keep every studio view in frame as the fitted axes change.
    radius = np.linalg.norm(data[0].vertices, axis=1).max()
    cam.K[:2, :2] /= max(1.0, radius / 1.045)
    return studio_camera(data, tex, cam, side, clay, material)


def studio_camera(data, tex, cam, side, clay=False, material=None):
    """Render an existing calibrated camera without changing its framing."""
    material = material or {}
    cutout = tex[:, :, 3] >= 0.46 * 255 if "weave" in material and not clay else None
    depth, uv = project_mesh(data, cam, side, side, True, cutout)
    visible = depth < 1e4
    col = sample_tex(tex[:, :, :3], uv).astype("f")
    from mesh import eval_grid

    normals = sample_tex(eval_grid(data, 512, 1024)[1], uv) @ cam.R.T
    key = unit(np.array([-0.42, -0.76, -0.56]))
    diffuse = (normals @ key).clip(0, 1)
    rim = (normals @ unit(np.array([0.8, -0.5, 0.2]))).clip(0, 1)
    gloss = (normals @ unit(key + [0, 0, -1])).clip(0, 1) ** 45
    if clay:
        col = (
            np.array([210.0, 203.0, 192.0])
            * (0.49 + 0.58 * diffuse + 0.32 * rim)[:, :, None]
            + gloss[:, :, None] * 11
        )
    else:
        col = (
            col * (0.82 + 0.25 * diffuse + 0.17 * rim)[:, :, None]
            + gloss[:, :, None] * 21
        )
    bg = np.array([244, 244, 240])
    opacity = material.get("opacity", 1.0)
    if (tex.shape[2] == 4 or opacity < 1) and not clay and cutout is None:
        edge = (1 - abs(normals[:, :, 2]).clip(0, 1)) ** 2
        alpha = opacity * (
            sample_tex(tex[:, :, 3], uv) / 255 if tex.shape[2] == 4 else 1
        )
        alpha = alpha + (1 - alpha) * edge
        col = (
            bg
            + (col - bg) * (alpha * (2 - alpha))[:, :, None]
            + (gloss * 66)[:, :, None]
        )
    col[~visible] = bg
    return np.clip(col, 0, 255).astype("uint8")
