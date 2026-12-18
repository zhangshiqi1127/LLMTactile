"""Multi-resolution visual hull from independently registered object views."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from orbit import color_model, video_frames
from reconstruction import interpolate
from registration import normalize, unit
from routing import silhouette
from run import write


def prepare(inputs, work, cfg):
    """Exclude the intermediate frames entirely from feature matching."""
    cv2.setNumThreads(2)
    for d in ("masks", "rgb"):
        (work / d).mkdir()
    photos = {f"p{i}": p for i, p in enumerate(cfg["photos"], 1)}
    model = color_model(cv2.imread(str(inputs / p)) for p in photos.values())
    video = inputs / cfg["video"]
    cap = cv2.VideoCapture(str(video))
    stride = max(4, 2 * round(cap.get(cv2.CAP_PROP_FRAME_COUNT) / 116))
    cap.release()

    def capture(key, img):
        mask = silhouette(img, model)
        h, w = mask.shape
        x, y, a, b = cv2.boundingRect(mask)
        if (
            min(x, y, w - a - x, h - b - y) <= 4
            or cv2.countNonZero(mask) < 0.03 * w * h
        ):
            return False
        for subdir, data in [("masks", mask), ("rgb", img)]:
            if not cv2.imwrite(str(work / subdir / (key + ".png")), data):
                raise OSError(key)
        return True

    stills = [k for k, p in photos.items() if capture(k, cv2.imread(str(inputs / p)))]
    frames = [k for k, img in video_frames(video, stride) if capture(k, img)]
    if len(frames) < 12:
        raise ValueError("可用完整轮廓不足 12 帧，请检查背景对比和画面裁剪。")
    pairs = {}
    for group in np.array_split(frames, 8):
        a = str(group[len(group) // 2])
        i = int(a[1:])
        pairs[f"v{i + 1:04d}"] = [a, f"v{i + 2:04d}"]
    wanted = set(pairs) | {b for a, b in pairs.values()}
    available = {
        k for k, img in video_frames(video, 1) if k in wanted and capture(k, img)
    }
    pairs = {
        k: ends for k, ends in pairs.items() if k in available and ends[1] in available
    }
    keys = sorted(set(stills + frames) | {b for a, b in pairs.values()})
    print(
        f"轮廓筛选后保留 {len(stills)} 张照片和 {len(frames)} 个视频视角，估计相机位姿"
    )
    with (work / "sfm.log").open("w") as log:
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("refinement.py")),
                str(work),
                *keys,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        raise ValueError(f"相机求解失败，详见 {work / 'sfm.log'}")
    import pycolmap as pc

    recon = [
        pc.Reconstruction(p)
        for p in sorted((work / "sparse").iterdir())
        if p.is_dir() and (p / "images.bin").exists()
    ]
    if not recon:
        raise ValueError(
            "无法通过物体表面纹理关联视角。请确保物体表面有稳定纹理、固定镜头、相邻视角重叠。"
        )
    model = max(recon, key=lambda m: m.num_reg_images())
    error = model.compute_mean_reprojection_error()
    if model.num_points3D() < 200 or not np.isfinite(error) or error > 2:
        raise ValueError("相机估计不可靠，纹理匹配点不足或重投影误差过大。")
    cams, cloud, _, scale = normalize(model, work)
    train = {k: cams[k] for k in stills + frames if k in cams}
    video_keys = [k for k in frames if k in cams]
    if len(video_keys) < 12 or scale <= 0:
        raise ValueError("缺少连通的相机轨迹，无法可靠雕刻形状。")
    # The capture convention is to start overhead. Align Z with this view.
    basis = train[video_keys[0]].R * np.array([[1], [-1], [-1]])
    # Correct small handheld tilt if a thin axis is well separated.
    eig, v = np.linalg.eigh(np.cov(cloud.T))
    if eig[0] < 0.48 * eig[1] and abs(v[:, 0] @ basis[2]) > 0.94:
        up = v[:, 0] * np.sign(v[:, 0] @ basis[2])
        y = unit(np.cross(up, basis[0]))
        basis = np.stack([np.cross(y, up), y, up])
    cloud = cloud @ basis.T
    cams = {k: c.change(np.zeros(3), 1, basis) for k, c in cams.items()}
    train = {k: cams[k] for k in train}
    dirs = unit(np.array([c.C for c in train.values()]))
    if (
        np.linalg.svd(dirs, compute_uv=False)[-1] < 0.15 * np.sqrt(len(dirs))
        or (dirs @ dirs.T).min() > -0.3
    ):
        raise ValueError("相机覆盖不足，请从顶部开始，补拍侧面一圈及不同俯仰角。")
    pairs = {k: ends for k, ends in pairs.items() if all(e in cams for e in ends)}
    if not pairs:
        raise ValueError("未配准到连续帧对，无法独立检查重投影。")
    chosen = [k for k in stills if k in train] or [video_keys[0]]
    while len(chosen) < min(len(train), 20):
        scores = {
            k: min(1 - c.R[2] @ train[j].R[2] for j in chosen)
            for k, c in train.items()
            if k not in chosen
        }
        key = max(scores, key=scores.get)
        if scores[key] < 0.007:
            break
        chosen.append(key)
    cfg.update(
        geometry="hull", camera_method="sfm", holdout=list(pairs), texture_views=chosen
    )
    cal = {
        "training_names": list(train),
        "step": 2,
        "camera_method": "sfm",
        "sfm_inputs": keys,
        "sample_stride": stride,
        "interpolation": pairs,
        "alignment": None,
        "sfm_error_px": float(error),
        "photo_matches": {k: {} for k in photos if k in train},
        "excluded_photos": [k for k in photos if k not in train],
    }
    write(work / "calibration.json", cal)
    scene = train.copy()
    for key, (a, b) in pairs.items():
        scene[key] = interpolate(cams[a], cams[b], 0.5, key)
    np.save(work / "cloud.npy", cloud)
    np.savez(
        work / "scene.npz",
        names=list(scene),
        K=[c.K for c in scene.values()],
        R=[c.R for c in scene.values()],
        C=[c.C for c in scene.values()],
        xyz=cloud,
        tip=np.zeros(3),
    )
    print(f"配准 {len(train)} 个训练视角，平均重投影误差 {error:.2f} px")
    return train, cloud


def distance_fields(work, train):
    fields = []
    for key, cam in train.items():
        m = cv2.imread(str(work / f"masks/{key}.png"), 0)
        d = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(
            255 - m, cv2.DIST_L2, 5
        )
        # Put the zero crossing at the foreground boundary.
        d -= 0.5 * np.sign(d)
        fields.append((cam, d))
    return fields


def refine_distance(grid, sdf, cloud, span):
    """Only shrink excess hull volume near locally planar SfM evidence.

    Repeated points on an interior wall need not generate any occluding
    contour. A local plane supported by several 3D points constrains it.
    Use the field gradient to disambiguate orientation. Avoid edges and
    sparsely observed or ambiguous regions.
    """
    from scipy.spatial import cKDTree

    idx = np.where((sdf > -0.05 * span) & (sdf < 0.10 * span))
    xyz = grid[idx]
    gradient = unit(np.stack([v[idx] for v in np.gradient(sdf)], 1))
    tree = cKDTree(cloud)
    updated = sdf.copy()
    values = sdf[idx]
    for j in range(0, len(xyz), 20000):
        sl = slice(j, j + 20000)
        pts = xyz[sl]
        dist, near = tree.query(pts, 12)
        local = cloud[near]
        c = local.mean(1)
        dx = local - c[:, None, :]
        eig, modes = np.linalg.eigh(dx.transpose(0, 2, 1) @ dx / len(near[0]))
        n = modes[:, :, 0]
        agree = (n * gradient[sl]).sum(1)
        measured = np.sum(n * (pts - c), 1) * np.sign(agree)
        influence = np.clip((abs(agree) - 0.42) * 3, 0, 1) * np.clip(
            (0.092 - dist[:, -1] / span) * 26, 0, 1
        )
        influence *= np.clip(1 - 9 * eig[:, 0] / np.maximum(eig[:, 1], 1e-10), 0, 1)
        # Only correct geometry inside the visual hull, with a small allowance
        # for curvature bias of the local approximation.
        values[sl] -= np.maximum(values[sl] - measured - 0.002 * span, 0) * influence
    updated[idx] = values
    return updated


def carve(fields, lo, hi, n, cloud=None):
    """Intersect silhouette cones using the second most restrictive distance.

    One erroneous silhouette may be ignored. Only evaluate finer geometry
    inside the previous bounds. Reject accidental cuts at the grid boundary.
    """
    import trimesh
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    step = (hi - lo).max() / (n - 1)
    axes = [
        low + np.arange(int(np.ceil((high - low) / step)) + 1, dtype="f") * step
        for low, high in zip(lo, hi)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).astype("f")
    flat = grid.reshape(-1, 3)
    field = np.empty(len(flat), "f")
    for start in range(0, len(flat), 160000):
        points = flat[start : start + 160000]
        a = b = np.full(len(points), 1e4, "f")
        for cam, d in fields:
            xyz = (points - cam.C.astype("f")) @ cam.R.T.astype("f")
            z = xyz[:, 2]
            f = np.float32(cam.K[0, 0])
            uv = xyz[:, :2] * (f / np.maximum(0.01, z))[:, None] + np.array(
                cam.K[:2, 2] - 0.5, "f"
            )
            offset = remap_flat(d, uv)
            offset *= z / f
            offset[z <= 0] = -100.0
            b = np.minimum(b, np.maximum(a, offset))
            a = np.minimum(a, offset)
        field[start : start + len(points)] = b
    sdf = gaussian_filter(field.reshape(grid.shape[:-1]), 0.85)
    if cloud is not None:
        sdf = gaussian_filter(refine_distance(grid, sdf, cloud, (hi - lo).max()), 0.72)
    if sdf.max() <= 0 or any(
        np.take(sdf, [0, -1], axis=i).max() >= 0 for i in range(3)
    ):
        raise ValueError("轮廓交集为空或超出求解范围，请检查相机覆盖和前景分割。")
    v, f, _, _ = marching_cubes(sdf, 0.0, allow_degenerate=False)
    body = trimesh.Trimesh(v * step + lo, f, process=False)
    if body.body_count > 1:
        pieces = sorted(body.split(only_watertight=False), key=lambda m: -m.area)
        if pieces[1].area > 0.05 * pieces[0].area:
            raise ValueError("多个明显分离的几何体，请检查分割与相机。")
        body = pieces[0]
    if body.volume < 0:
        body.invert()
    if len(body.faces) > 36000:
        body = body.simplify_quadric_decimation(face_count=36000)
    trimesh.smoothing.filter_taubin(body, lamb=0.48, nu=0.5, iterations=6)
    return body


def remap_flat(image, uv):
    # OpenCV remap can only handle 16-bit image dimensions.
    count = len(uv)
    xy = np.empty(((count + 511) // 512 * 512, 2), np.float32)
    xy[:count] = uv
    xy[count:] = 0
    return cv2.remap(
        image, xy.reshape(-1, 512, 2), None, cv2.INTER_LINEAR, borderValue=-5000
    ).ravel()[:count]


def uv_chart(body, label):
    import xatlas

    atlas = xatlas.Atlas()
    atlas.add_mesh(np.array(body.vertices, "f"), np.array(body.faces, "uint32"))
    pack = xatlas.PackOptions()
    pack.padding = 6
    pack.resolution = 1024
    atlas.generate(pack_options=pack)
    vmap, tri, uv = atlas[0]
    if not np.array_equal(vmap[tri], body.faces):
        raise ValueError("UV 展开后面索引不一致。")
    return {
        label + "_vertices": body.vertices,
        label + "_index": vmap.astype("int64"),
        label + "_tri": tri.astype("int64"),
        label + "_uv": uv,
    }


def fit(work, train, cloud):
    from export import geometry_check
    from mesh import project_mesh

    fields = distance_fields(work, train)
    low, high = np.percentile(cloud, [0.2, 99.8], axis=0)
    margin = 0.26 * np.max(high - low)
    lo, hi = low - margin, high + margin
    history = []
    best = -1.0
    for level, n in enumerate([48, 84, 136]):
        try:
            body = carve(fields, lo, hi, n, cloud if level else None)
            geometry_check(body, allow_handles=True)
        except ValueError as e:
            if level == 0:
                raise
            history.append({"level": level, "error": str(e)})
            break
        scores = []
        for cam, d in fields:
            depth, _ = project_mesh(
                (body, None, body.faces, np.zeros((len(body.vertices), 2)), None),
                cam,
                *d.shape,
            )
            mask = depth < 1e4
            scores.append(
                np.count_nonzero((d > 0) & mask) / np.count_nonzero((d > 0) | mask)
            )
        score = float(np.mean(scores))
        history.append(
            {
                "level": level,
                "resolution": n,
                "training_iou": score,
                "euler": int(body.euler_number),
                "bounds": [lo.tolist(), hi.tolist()],
            }
        )
        print(f"体素长边 {n}，训练轮廓 IoU {score:.2%}，欧拉示性数 {body.euler_number}")
        if level == 0:
            direct = body
        if score > best:
            best, chosen, optimized = score, level, body
        lo, hi = body.bounds + np.array([[-1], [1]]) * body.extents.max() * 0.09
    write(work / "trace.json", {"history": history, "chosen": chosen})
    if best < 0.78:
        raise ValueError("训练轮廓一致性差，请检查分割和相机，避免输出错误模型。")
    np.savez(
        work / "fit.npz",
        **uv_chart(direct, "direct"),
        **uv_chart(optimized, "optimized"),
    )


def reconstruct_hull(inputs, work, cfg):
    try:
        import fast_simplification  # noqa: F401
        import skimage  # noqa: F401
        import xatlas  # noqa: F401
    except ImportError as e:
        raise ValueError(
            "自由形状模式需要安装 scripts/phone_mesh/requirements.txt 中的依赖。"
        ) from e
    train, cloud = prepare(inputs, work, cfg)
    print("[2/4] 从粗到细求多视角轮廓交集")
    fit(work, train, cloud)
