"""End-to-end stress test with a known block or ring and synthetic phone views."""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import trimesh
from evaluate import look_at
from mesh import mesh, project_mesh, sample_tex
from scipy.spatial.transform import Rotation
from shape import Surface

ROOT = Path(__file__).resolve().parents[2]
AXES = np.array([1.0, 0.83, 0.68])
POWER = 3.4


def fixture():
    # Warp sphere vertices onto an analytic superellipsoid. Its shape and poses
    # are not supplied to the reconstruction. Only the horizontal width is known.
    surface = mesh(np.ones(Surface().size), np.zeros(3), w=112, h=72, stem=False)
    m = surface[0]
    m.vertices = (
        m.vertices / np.linalg.norm(m.vertices / AXES, ord=POWER, axis=1)[:, None]
    )
    rng = np.random.default_rng(124)
    tex = np.empty((512, 1024, 3), np.uint8)
    tex[:] = [40, 125, 195]
    for u, v, r in rng.integers([0, 0, 2], [1024, 512, 8], (2800, 3)):
        cv2.circle(
            tex,
            (int(u), int(v)),
            int(r),
            (87, 187, 228) if u % 2 else (20, 65, 135),
            -1,
        )
    return surface, tex


def render(surface, tex, i, photo=False):
    side = 480
    az = -90 + 360 * np.clip((i - 35) / 185, 0, 1)
    el = np.interp(i, [0, 40, 213, 259], [83, 13, 5, -79])
    cam = look_at(az, el, side)
    cam.R = Rotation.from_euler("z", np.sin(i / 50.0) * 0.16).as_matrix() @ cam.R
    cam.K[0, 0] = cam.K[1, 1] = side * (1.42 if photo else 0.94)
    cam.C = -cam.R[2] * (4.68 if photo else 3.25)
    depth, uv = project_mesh(surface, cam, side, side, True)
    image = sample_tex(tex, uv)
    image[depth > 100] = [216, 214, 212]
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def torus():
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 145), np.linspace(0, 2 * np.pi, 65))
    r = 0.68 + 0.32 * np.cos(b)
    verts = np.stack((r * np.cos(a), r * np.sin(a), 0.32 * np.sin(b)), -1)
    i = np.arange(a.size).reshape(a.shape)[:-1, :-1].ravel()
    tri = np.vstack([np.c_[i, i + 1, i + 146], np.c_[i, i + 146, i + 145]])
    m = trimesh.Trimesh(verts.reshape(-1, 3), tri, process=False)
    rng = np.random.default_rng(158)
    tex = np.zeros((448, 960, 3), np.uint8)
    tex[:] = [45, 164, 102]
    for u, v, r in rng.integers([0, 0, 2], [960, 448, 8], (4300, 3)):
        cv2.circle(
            tex,
            (int(u), int(v)),
            int(r),
            (127, 230, 167) if u % 2 else (12, 62, 29),
            -1,
        )
    return (m, None, tri, np.c_[a.ravel(), b.ravel()] / (2 * np.pi), None), tex


def ring_error(body):
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist

    # Uniform surface sampling. Retain tilt/centering error, only scale and
    # center the mesh as in export. This distance is deliberately one-way.
    pts = trimesh.sample.sample_surface(body, 50000, seed=34)[0]
    xy = body.vertices[:, :2]
    width = pdist(xy[ConvexHull(xy).vertices]).max()
    x, y, z = ((pts - body.bounds.mean(0)) * 100 / width).T
    err = np.abs(np.hypot(np.hypot(x, y) - 34, z) - 16)
    return {
        "euler": int(body.euler_number),
        "height_mm": float(body.extents[2] * 100 / width),
        "mean_estimate_to_surface_mm": float(err.mean()),
        "p95_mm": float(np.percentile(err, 95)),
    }


def ring_check(out):
    from hull import carve, distance_fields
    from registration import scene

    work = out / "work"
    cfg = json.loads((out / "config.json").read_text())
    trace = json.loads((work / "trace.json").read_text())
    cams = scene(work)[0]
    train = {k: c for k, c in cams.items() if k not in cfg["holdout"]}
    step = trace["history"][trace["chosen"]]
    # A silhouette-only control using the same poses, grid and bounds.
    baseline = carve(
        distance_fields(work, train), *np.array(step["bounds"]), step["resolution"]
    )
    fitted = trimesh.load(
        out / "asset" / f"{cfg['asset_name']}_surface.ply", process=False
    )
    if not fitted.is_volume or fitted.euler_number != 0:
        raise ValueError("Ring topology was lost")
    return {
        "fixture": "synthetic torus",
        "height_gt_mm": 32,
        "width_gt_mm": 100,
        "without_points": ring_error(baseline),
        "release": ring_error(fitted),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, help="new test directory")
    parser.add_argument("--shape", choices=["block", "ring"], default="block")
    args = parser.parse_args()
    ring = args.shape == "ring"
    test = args.directory.resolve()
    test.mkdir(parents=True)
    capture = test / ("sample_02" if ring else "blue_block")
    capture.mkdir()
    data, texture = torus() if ring else fixture()
    video = cv2.VideoWriter(
        str(capture / "orbit.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (480, 480)
    )
    if not video.isOpened():
        raise OSError("Cannot encode fixture")
    for i in range(260):
        video.write(render(data, texture, i))
    video.release()
    for i in [1, 20, 44, 104, 170, 240, 258] if ring else [1, 43, 98, 147, 204, 258]:
        cv2.imwrite(str(capture / f"view_{i:03d}.jpg"), render(data, texture, i, True))
    meta = {
        "name": "合成测试 02" if ring else "蓝色圆角方块 · 合成测试",
        "width_mm": 100 if ring else 80,
        "mass_g": None,
        "notes": {"source": "synthetic"},
    }
    (capture / "object.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    out = test / "output"
    subprocess.run(
        [
            str(ROOT / "reconstruct"),
            str(capture),
            "--texture-width",
            "1024",
            "--out",
            str(out),
        ],
        check=True,
    )
    if ring:
        result = ring_check(out)
    else:
        estimates = json.loads((out / "asset/info.json").read_text())["dimensions"]
        true_height = (
            80 * AXES[2] / np.linalg.norm(AXES[:2], ord=2 * POWER / (POWER - 2))
        )
        result = {
            "fixture": "synthetic superellipsoid",
            "axes": AXES.tolist(),
            "exponent": POWER,
            "height_gt_mm": float(true_height),
            "height_fit_mm": estimates["height_mm"],
            "height_error_pct": float(100 * (estimates["height_mm"] / true_height - 1)),
        }
    print(result)
    (test / "ground_truth_check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
