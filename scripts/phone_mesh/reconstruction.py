"""Lightweight camera and silhouette estimation for compact, rounded objects."""

import itertools
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from orbit import (
    analyze,
    color_model,
    mask_for,
    match_photos,
    metric,
    motion,
    number,
    orient,
    video_frames,
)
from registration import Camera, support
from run import write
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from shape import Surface, direction, grid, tangent_indices, uv_of


def pose(f, work, radii):
    # Undo the image ellipse stretch under a weak-perspective approximation.
    u, _, v = np.linalg.svd(f.axes @ f.R[:2] / radii, full_matrices=False)
    rows = u @ v
    R = np.vstack([rows, np.cross(*rows)])
    K = np.diag([f.axes.trace() / (2 * f.depth_ratio)] * 2 + [1.0])
    K[:2, 2] = f.center + 0.5
    cam = Camera(f.key, K, R, np.zeros(3))
    n = support(cam, work)
    if len(n) < 60:
        raise ValueError(f"Incomplete silhouette: {f.key}")
    target = np.linalg.norm(n * radii, axis=1)
    start = np.linalg.lstsq(n, target, rcond=None)[0]
    cam.C = least_squares(
        lambda c: n @ c - target, start, loss="soft_l1", f_scale=0.015
    ).x
    if -(R @ cam.C)[2] < 1.5:
        raise ValueError(f"Unstable camera: {f.key}")
    return cam


def interpolate(a, b, frac, key):
    delta = Rotation.from_matrix(b.R @ a.R.T).as_rotvec()
    R = Rotation.from_rotvec(delta * frac).as_matrix() @ a.R
    C = R.T @ ((1 - frac) * (a.R @ a.C) + frac * (b.R @ b.C))
    return Camera(key, (1 - frac) * a.K + frac * b.K, R, C)


def align_passes(sections, work, radii):
    """Align azimuth by consistent deviations from an axisymmetric ellipsoid.
    This is a weak constraint, especially on perfectly round objects.
    """

    def signature(group):
        rows = []
        for cam in group:
            n = support(cam, work, 72)
            diff = n @ cam.C - np.linalg.norm(n * radii, axis=1)
            rows.append(np.c_[n, np.clip(diff, -0.045, 0.045)])
        obs = np.vstack(rows)
        lon = np.arange(180) * np.pi / 90
        z = np.linspace(-0.42, 0.42, 9)[:, None]
        xy = np.sqrt(1 - z * z)
        query = np.stack(
            np.broadcast_arrays(xy * np.cos(lon), xy * np.sin(lon), z), axis=2
        )
        w = np.exp(75 * (query @ obs[:, :3].T - 1))
        return (w @ obs[:, 3]) / (w.sum(2) + 1)

    a, b = map(signature, sections)
    losses = np.array(
        [np.mean(abs(a - np.roll(b, s, axis=1))) for s in range(a.shape[1])]
    )
    yaw = int(np.argmin(losses)) * 2
    rot = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    for cam in sections[1]:
        cam.R = cam.R @ rot.T
        cam.C = rot @ cam.C
    return rot, {
        "yaw_deg": yaw,
        "best_error": float(losses.min()),
        "median_error": float(np.median(losses)),
    }


def select_frames(group, n, ntest, step):
    # Set aside frames BETWEEN regular samples. Never track those frames.
    usable = [f for f in group[2:-2] if 0.82 < f.visible < 1.033 and f.quality > 0.45]
    if len(usable) < 8:
        raise ValueError(
            "Too few clear, unoccluded frames. Keep the subject fully in view."
        )
    train = [
        max(chunk, key=lambda f: f.quality)
        for chunk in np.array_split(usable, min(len(usable), n))
    ]
    # Area ratio alone is misleading for non-elliptical silhouettes.
    irregular = np.median([f.visible for f in usable]) < 0.985
    options = [
        (a, b)
        for a, b in itertools.pairwise(usable)
        if number(b) - number(a) == step
        and (
            (irregular and not (a.clipped or b.clipped))
            or min(a.visible, b.visible) > 0.992
        )
    ]
    tests = {}
    for block in (
        np.array_split(np.arange(len(options)), min(ntest, len(options)))
        if options
        else []
    ):
        a, b = options[block[len(block) // 2]]
        key = f"v{number(a) + step // 2:04d}"
        tests[key] = (a, b)
    return train, tests


def choose_texture(photos, refs, budget=20):
    # Start with registered stills and cover missing directions with sharp video.
    chosen = list(photos)
    pool = list(refs)
    while pool and len(chosen) < budget + len(photos):
        q = np.array([f.quality for f in pool])
        if chosen:
            separation = 1 - np.max(
                np.array([f.R[2] for f in pool]) @ np.array([f.R[2] for f in chosen]).T,
                axis=1,
            )
            q = q**0.38 * separation
        chosen.append(pool.pop(np.argmax(q)))
    return [f.key for f in chosen]


def prepare_orbit(inputs, work, cfg):
    def read(file):
        img = cv2.imread(str(inputs / file))
        if img is None:
            raise ValueError(f"Cannot decode {file}")
        return img

    video = inputs / cfg["video"]
    model = color_model(read(p) for p in cfg["photos"])
    photos = []
    for i, p in enumerate(cfg["photos"], 1):
        frame = analyze(read(p), f"p{i}", model)
        if frame is not None:
            photos.append(frame)
    groups, step = motion(video, model)
    if not groups or len(groups[0]) < 24:
        raise ValueError(
            "径向模式未找到至少 24 个连续可信视角。长条物体可试 --geometry sweep。请检查物体是否完整入镜、遮挡和背景对比度。"
        )
    cutoff = max(24, 0.24 * len(groups[0]))
    passes = sorted(
        [g for g in groups[:2] if len(g) >= cutoff], key=lambda a: number(a[0])
    )
    if cfg.get("single_pass"):
        passes = [groups[0]]
    from ellipsoid import complete_stills, initialize

    triaxial = initialize(passes, groups, photos, cfg.get("single_pass"))
    extra, links = [], []
    if triaxial:
        radii, extra, links = triaxial
        cfg["triaxial"] = True
        print(f"分别估计三个轴长，补回 {len(extra)} 段有重叠特征的视频。")
    else:
        axes, _ = orient(passes[0])
        tensor = axes @ metric(passes[0]) @ axes.T
        radii = np.array([1.0, 1.0, tensor[2, 2] / np.mean(tensor.diagonal()[:2])])
    sections = []
    tests = {}
    for i, group in enumerate(passes):
        if not triaxial:
            B = axes if not i else np.diag([1, -1, -1]) @ orient(group)[0]
            for f in group:
                f.R = f.R @ B.T
        train, test = select_frames(group, 40 if not i else 24, 5 if not i else 3, step)
        sections.append(train)
        tests.update(test)
    if not tests:
        raise ValueError("No pairs for validation. Keep the whole outline in frame.")
    if np.linalg.norm(np.ptp([f.R[2] for f in sections[0]], axis=0)) < 0.6:
        raise ValueError("Insufficient camera motion. Record a full orbit.")
    for group in extra:
        eligible = [
            f for f in group[2:-2] if 0.82 < f.visible < 1.025 and f.quality > 0.45
        ]
        if len(eligible) >= 4:
            count = min(len(eligible), max(5, round(len(group) / 5)))
            sections.append(
                [
                    max(block, key=lambda f: f.quality)
                    for block in np.array_split(eligible, count)
                ]
            )
    refs = [f for section in sections for f in section]
    targets = {f.key: f for f in refs + [f for pair in tests.values() for f in pair]}
    (work / "masks").mkdir()
    (work / "rgb").mkdir()

    def save(item):
        key, im = item
        mask = mask_for(im, model)
        if cv2.countNonZero(mask) < 0.02 * mask.size:
            raise ValueError(f"Invalid mask for {key}")
        for folder, m in [("masks", mask), ("rgb", im)]:
            if not cv2.imwrite(str(work / folder / (key + ".png")), m):
                raise OSError(key)

    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                save,
                (
                    (key, img)
                    for key, img in video_frames(video, 1)
                    if key in tests or key in targets
                ),
            )
        )
    cams = {key: pose(f, work, radii) for key, f in targets.items()}
    section_cams = [[cams[f.key] for f in section] for section in sections]
    alignment = None
    if len(passes) == 2 and triaxial:
        alignment = {"method": "principal_axes", "flip": "long_axis"}
    elif len(passes) == 2:
        rot, alignment = align_passes(section_cams, work, radii)
        # Also rotate non-training endpoints for interpolation and all video
        # references for registration of the stills in the same coordinates.
        for f in passes[1]:
            f.R = f.R @ rot.T
            if f.key in cams and f.key not in {a.key for a in sections[1]}:
                cams[f.key] = pose(f, work, radii)
    print(
        "Video tracks", [(g[0].key, g[-1].key, len(g)) for g in passes], "radii", radii
    )
    matched = match_photos(photos, passes + extra)
    if triaxial:
        complete_stills(
            photos,
            matched,
            passes + extra,
            radii,
            lambda f: read(cfg["photos"][number(f) - 1]),
            video,
            step,
        )
    accepted = [f for f in photos if f.key in matched]
    skipped = [
        f"p{j}" for j in range(1, len(cfg["photos"]) + 1) if f"p{j}" not in matched
    ]
    print("Registered stills", list(matched), "excluded", skipped)
    for f in accepted:
        save((f.key, read(cfg["photos"][number(f) - 1])))
        cams[f.key] = pose(f, work, radii)
    train = [f.key for f in refs + accepted]
    backend = cfg.get("poses", "auto")
    rich = (
        len(matched) >= 3
        and np.median([p.get("inliers", 0) for p in matched.values()]) >= 45
    )
    cfg["camera_method"] = "flow"
    reason = None
    if backend == "sfm" or (backend == "auto" and rich):
        from refinement import refine

        print("特征较多，尝试 CPU 稀疏重建和相机联合优化")
        try:
            refined, cloud, axes_fit = refine(work, cams, {f.key for f in sections[0]})
        except (
            subprocess.CalledProcessError,
            ValueError,
            RuntimeError,
            ImportError,
            np.linalg.LinAlgError,
        ) as error:
            if backend == "sfm":
                raise ValueError(
                    f"稀疏重建未通过，详见 work/sfm.log。{error}"
                ) from error
            reason = str(error)
            print("稀疏配准不完整，保留光流估计。", reason)
        else:
            cams = refined
            radii = axes_fit
            np.save(work / "cloud.npy", cloud)
            cfg["camera_method"] = "sfm"
            print("相机联合优化完成，稀疏点数", len(cloud))
            for f in refs + accepted:
                f.R = cams[f.key].R
    scene = {k: cams[k] for k in train}
    for key, (a, b) in tests.items():
        scene[key] = interpolate(cams[a.key], cams[b.key], (step // 2) / step, key)
    cfg.update(
        holdout=list(tests),
        texture_views=choose_texture(accepted, refs),
        radii=radii.tolist(),
    )
    write(
        work / "calibration.json",
        {
            "training_names": train,
            "camera_method": cfg["camera_method"],
            "fallback_reason": reason,
            "model": model,
            "photo_matches": matched,
            "excluded_photos": skipped,
            "tracks": [[g[0].key, g[-1].key, len(g)] for g in groups],
            "passes": [g[0].key for g in passes],
            "extra_tracks": [[g[0].key, g[-1].key] for g in extra],
            "track_links": links,
            "step": step,
            "interpolation": {k: [a.key, b.key] for k, (a, b) in tests.items()},
            "alignment": alignment,
        },
    )
    return scene


def fit_orbit(work, cfg, cams):
    """IRLS on the current tangent planes. Keep the best training objective."""
    train = [v for k, v in cams.items() if k not in cfg["holdout"]]
    planes = [support(c, work, 108) for c in train]
    normals = np.vstack(planes)
    limits = np.concatenate([n @ c.C for n, c in zip(planes, train)])
    model = Surface()
    reg = model.regularizer()
    u, v = grid(104, 65)
    rays = direction(u, v)
    sample = model.basis(u, v)
    initial = sparse.linalg.lsqr(
        sample, 1 / np.linalg.norm(rays / cfg["radii"], axis=1), atol=1e-9, btol=1e-9
    )[0]
    points = np.empty((0, 3))
    if cfg.get("camera_method") == "sfm":
        points = np.load(work / "cloud.npy")
        observed = model.basis(*uv_of(points))
        target = np.linalg.norm(points, axis=1)
        density = observed @ (observed.T @ np.ones(len(points)))
        point_weight = np.sqrt(8 / np.clip(density, 5, 80))
    ctrl = initial.copy()
    log = []
    best = np.inf
    for i in range(11):
        idx = tangent_indices(normals, rays * (sample @ ctrl)[:, None])
        a = sample[idx].multiply((normals * rays[idx]).sum(1)[:, None])
        err = a @ ctrl - limits
        energy = float(np.mean(np.sqrt(err**2 + 0.012**2)))
        if len(points):
            residual = observed @ ctrl - target
            energy += float(np.mean(np.sqrt(residual**2 + 0.012**2) * point_weight))
        log.append(
            {
                "iteration": i,
                "robust_error": energy,
                "median_abs_error": float(np.median(abs(err))),
            }
        )
        if energy < best:
            best = energy
            chosen = ctrl.copy()
            epoch = i
        if i == 10:
            break
        s = max(0.009, 0.035 * 0.68**i)
        w = (1 + (err / s) ** 2) ** (-0.375)
        mat = sparse.vstack([a.multiply(w[:, None]), 2.2 * reg], format="csr")
        rhs = np.r_[limits * w, 2.2 * (reg @ initial)]
        if len(points):
            weights = point_weight * (1 + (residual / (s * 1.5)) ** 2) ** (-0.375)
            mat = sparse.vstack(
                [mat, observed.multiply(weights[:, None])], format="csr"
            )
            rhs = np.r_[rhs, target * weights]
        update = sparse.linalg.spsolve((mat.T @ mat).tocsc(), mat.T @ rhs)
        ctrl = 0.3 * ctrl + 0.7 * update
        if not np.isfinite(ctrl).all() or ctrl.min() < 0.15:
            raise ValueError("Unstable radial fit")
    print(
        "Selected iteration",
        epoch,
        "median training residual",
        log[0]["median_abs_error"],
        "->",
        log[epoch]["median_abs_error"],
    )
    write(work / "trace.json", {"chosen": epoch, "history": log})
    np.savez(work / "fit.npz", direct=initial, optimized=chosen)
    np.savez(
        work / "scene.npz",
        names=list(cams),
        K=[c.K for c in cams.values()],
        R=[c.R for c in cams.values()],
        C=[c.C for c in cams.values()],
        xyz=points,
        tip=np.zeros(3),
    )
