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
            k: (
                float(np.mean([view[k] for view in r.values()]))
                if all(view[k] is not None for view in r.values())
                else None
            )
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

    from mesh import raster

    # Interpolate the actual vertex normals at the same hit as the UV.
    # A second low-resolution UV atlas mixes unrelated islands at seams.
    mesh, index, tri, uv, _ = data
    projected = (mesh.vertices - cam.C) @ cam.R.T @ cam.K.T
    projected[:, :2] /= projected[:, 2:]
    norm = mesh.vertex_normals @ cam.R.T
    attributes = np.c_[uv, norm if index is None else norm[index]]
    opacity = material.get("opacity", 1.0)
    clear = (tex.shape[2] == 4 or opacity < 1) and not clay and cutout is None
    rough = material.get("roughness", 0.56)
    key = unit(np.array([-0.42, -0.76, -0.56], "f"))
    fill = unit(np.array([0.8, -0.5, 0.2], "f"))
    half = unit(key - np.array([0, 0, 1], "f"))
    out = np.full((side, side, 3), [244, 244, 240], "f")
    for far in ([True, False] if clear else [False]):
        # Negating all depths inverts the depth test, preserving perspective
        # weights. For a transparent shell, composite far then near.
        screen = projected.copy()
        if far:
            screen[:, 2] *= -1
        depth, hit = raster(
            screen,
            np.asarray(mesh.faces),
            tri,
            attributes,
            side,
            side,
            True,
            False,
            cutout,
        )
        seen = depth < 1e4
        coords = hit[:, :, :2]
        normals = unit(hit[seen, 2:])
        if far:
            normals *= -1
        diffuse = (normals @ key).clip(0, 1)
        rim = (normals @ fill).clip(0, 1)
        cosine = abs(normals[:, 2]).clip(0, 1)
        gloss = (normals @ half).clip(0, 1) ** (12 + 100 * (1 - rough) ** 2)
        if clay:
            out[seen] = (
                np.array([210.0, 203.0, 192.0])
                * (0.49 + 0.58 * diffuse + 0.32 * rim)[:, None]
                + gloss[:, None] * 11
            )
            continue
        col = sample_tex(tex[:, :, :3], coords)[seen].astype("f")
        col *= (0.82 + 0.25 * diffuse + 0.17 * rim)[:, None]
        col += (gloss * (4 + 32 * (1 - rough)))[:, None]
        # A wide strip light on polished surfaces. Preserve matte fabric.
        rx = -2 * normals[:, 0] * normals[:, 2]
        stripe = np.exp(-(((rx + 0.67) / (0.055 + 0.14 * rough)) ** 2))
        metal = material.get("metallic", 0)
        col += ((15 * (1 - rough) ** 3 + metal * 60) * stripe)[:, None]
        if clear:
            alpha = opacity * (
                sample_tex(tex[:, :, 3], coords)[seen] / 255
                if tex.shape[2] == 4
                else 1.0
            )
            edge = (1 - cosine) ** 3
            alpha = alpha + (1 - alpha) * edge
            out[seen] += (col - out[seen]) * alpha[:, None]
            out[seen] += (
                (gloss * 53 + stripe * 14 + edge * 14) * (0.44 if far else 1)
            )[:, None]
        else:
            out[seen] = col
    return out.clip(0, 255).astype("uint8")
