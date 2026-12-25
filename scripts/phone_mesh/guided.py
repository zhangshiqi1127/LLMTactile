"""Dimension-constrained surface fitting from independently outlined views.

The optional reconstruction.json contains capture-specific human annotations.
Only the two bracketing frames of each clip are used during optimization.
"""

import cv2
import numpy as np
import trimesh
from hull import uv_chart
from mesh import project_mesh
from reconstruction import interpolate
from registration import Camera
from run import write
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def rescale(vertices, size):
    return (
        (vertices - (vertices.min(0) + vertices.max(0)) / 2)
        * size
        / np.ptp(vertices, axis=0)
    )


def rings(rows, size, axis):
    """Loft rounded rectangles or circles along the object's Z or X axis."""
    order = [1, 2, 0] if axis == "x" else [0, 1, 2]
    a, b, c = size[order] / 2
    circles = all(len(row) == 2 for row in rows)
    sections = []
    for row in rows:
        z = row[0] * c
        if circles:
            angle = np.arange(112) * np.pi / 56
            xy = np.column_stack([np.cos(angle) * a, np.sin(angle) * b]) * row[1]
        else:
            x, y = row[1] * a, row[2] * b
            r = min(x, y) * min(0.999, row[3])
            path = []
            for i, signs in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
                theta = np.linspace(0, np.pi / 2, 11) + i * np.pi / 2
                arc = (
                    np.array([x - r, y - r]) * signs
                    + r * np.array([np.cos(theta), np.sin(theta)]).T
                )
                path.extend(arc)
                end = arc[-1].copy()
                end[i % 2] *= -1
                path.extend(np.linspace(arc[-1], end, 13)[1:-1])
            xy = np.array(path)
            # Give long sides a very slight crown, avoiding collinear strips after float32 export.
            xy *= 1.0 - 0.002 * (xy[:, ::-1] / [y, x]) ** 2
        sections.append(np.column_stack([xy, np.full(len(xy), z)]))
    if not circles:
        # Concentric end rings keep control-field deformation local on long caps.
        def inset(ring, t):
            v = ring.copy()
            v[:, :2] *= t
            v[:, 2] *= 1 + 0.001 * (1 - t * t)
            return v

        levels = np.arange(0.1, 1, 0.1)
        sections = (
            [inset(sections[0], t) for t in levels]
            + sections
            + [inset(sections[-1], t) for t in levels[::-1]]
        )
    n = len(xy)
    vertices = np.vstack(
        [*sections, [0, 0, sections[0][0, 2]], [0, 0, sections[-1][0, 2]]]
    )
    idx = np.arange(n * (len(sections) - 1))
    nxt = idx - idx % n + (idx + 1) % n
    tri = np.vstack([np.c_[idx, nxt, nxt + n], np.c_[idx, nxt + n, idx + n]])
    idx = np.arange(n)
    end = n * (len(sections) - 1)
    tri = np.vstack(
        [
            tri,
            np.c_[idx * 0 + end + n, (idx + 1) % n, idx],
            np.c_[idx * 0 + end + n + 1, idx + end, (idx + 1) % n + end],
        ]
    )
    return trimesh.Trimesh(vertices[:, np.argsort(order)], tri, process=False)


def compound(parts):
    """Smooth union of superellipsoids in a normalized object frame."""
    from skimage.measure import marching_cubes

    axis = np.linspace(-1.55, 1.55, 169, dtype="f")
    grid = np.ix_(axis, axis, axis)
    field = np.full([len(axis)] * 3, 10, "f")
    for center, rad, p, smooth in parts:
        sdf = (
            sum(abs((x - c) / r) ** p for x, c, r in zip(grid, center, rad)) ** (1 / p)
            - 1
        ) * min(rad)
        h = np.maximum(0, smooth - abs(field - sdf)) / smooth
        field = np.minimum(field, sdf) - h * h * smooth * 0.25
    v, f, _, _ = marching_cubes(field, 0, allow_degenerate=False)
    body = trimesh.Trimesh(v, f, process=False)
    if body.volume < 0:
        body.invert()
    if len(body.faces) > 29000:
        body = body.simplify_quadric_decimation(face_count=29000)
    trimesh.smoothing.filter_taubin(body, iterations=4)
    # Keep part membership in the implicit field's coordinates, before rescaling.
    xyz = axis[0] + body.vertices * (axis[1] - axis[0])
    distances = [
        (np.linalg.norm((xyz - center) / rad, ord=p, axis=1) - 1) * min(rad)
        for center, rad, p, _ in parts
    ]
    body.vertex_attributes["part_id"] = np.argmin(distances, axis=0)
    return body


def prior(guide, obj):
    keys = ("width", "depth", "height")
    sizes = [obj.get(x + "_mm") or guide.get("size_mm", {}).get(x) for x in keys]
    if "aspect_xyz" in guide:
        ratio = np.asarray(guide["aspect_xyz"], dtype=float)
        if (
            ratio.shape != (3,)
            or not np.isfinite(ratio).all()
            or min(ratio) <= 0
            or "size_mm" in guide
        ):
            raise ValueError(
                "aspect_xyz 需给出宽、深、高三个正比值，不与 size_mm 混用。"
            )
        scale = next((s / r for s, r in zip(sizes, ratio) if s), 1.0)
        sizes = [s or r * scale for s, r in zip(sizes, ratio)]
    if not all(sizes) or min(sizes) <= 0:
        raise ValueError(
            "请补齐 object.json 的三轴尺寸，或在 reconstruction.json 里填 size_mm 作为估计。"
        )
    size = 2 * np.array(sizes) / max(sizes)
    if "template" in guide:
        from templates import build

        body = build(size, guide["template"])
    elif "parts" in guide:
        body = compound(guide["parts"])
    else:
        body = rings(guide["sections"], size, guide.get("axis", "z"))
    body.vertices = rescale(body.vertices, size)
    if not body.is_volume or body.body_count != 1:
        raise ValueError("形状先验未形成单一封闭体。")
    from export import geometry_check

    geometry_check(body, expected_handles=guide.get("expected_handles", 0))
    return body, size


def outline_seed(entry):
    """Construct a silhouette from elliptical rim landmarks even on clear objects."""
    if "rims" not in entry:
        return entry.get("outline", [])
    rims = np.asarray(entry["rims"], float)
    if (
        "outline" in entry
        or rims.ndim != 2
        or rims.shape[1] != 5
        or len(rims) < 2
        or not np.isfinite(rims).all()
        or np.any(rims[:, 2:4] <= 0)
    ):
        raise ValueError("请单独给出至少两条椭圆边界，每条为中心、两个半径和旋转角")
    t = np.arange(96) * np.pi / 48
    loops = []
    for x, y, a, b, theta in rims:
        c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
        loops.append(np.c_[a * np.cos(t), b * np.sin(t)] @ [[c, s], [-s, c]] + [x, y])
    return cv2.convexHull(np.vstack(loops).astype("f")).ravel().tolist()


def segment(im, seed, band, holes=()):
    # Loose contour strokes are *image annotations*, never predicted mesh masks.
    h, w = im.shape[:2]
    scale = 600 / max(h, w)
    img = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    poly = np.array(seed).reshape(-1, 2)
    coarse = np.zeros(img.shape[:2], "uint8")
    if len(poly) == 2:
        center, axes = poly.mean(0), (poly[1] - poly[0]) / 2
        cv2.ellipse(
            coarse,
            tuple(np.rint(center * 2).astype(int)),
            tuple(np.rint(axes * 2).astype(int)),
            0,
            0,
            360,
            1,
            -1,
        )
    else:
        cv2.fillPoly(coarse, [np.rint(poly * 2).astype("int32")], 1)
    for loop in holes:
        inner = np.asarray(loop, float).reshape(-1, 2)
        if len(inner) < 3:
            raise ValueError("内轮廓至少需要三个点")
        cv2.fillPoly(coarse, [np.rint(inner * 2).astype("int32")], 0)
    if band:
        dist = cv2.distanceTransform(coarse, cv2.DIST_L2, 5) - cv2.distanceTransform(
            1 - coarse, cv2.DIST_L2, 5
        )
        labels = np.where(
            dist > 2 * band, 1, np.where(dist < -2 * band, 0, coarse + 2)
        ).astype("uint8")
        if (labels == 1).any() and (labels == 0).any():
            cv2.setRNGSeed(7)
            cv2.grabCut(img, labels, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
            refined = cv2.morphologyEx(
                labels % 2, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")
            )
            contours = cv2.findContours(
                refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            if contours:
                fg = cv2.drawContours(
                    np.zeros_like(coarse),
                    [max(contours, key=cv2.contourArea)],
                    0,
                    1,
                    -1,
                )
                if holes:
                    # Keep only background components confirmed by the inner loops.
                    _, labels = cv2.connectedComponents(1 - refined)
                    for loop in holes:
                        seed = np.zeros_like(fg)
                        pts = np.rint(np.asarray(loop).reshape(-1, 2) * 2).astype(
                            "int32"
                        )
                        cv2.fillPoly(seed, [pts], 1)
                        ids = labels[seed > 0]
                        if not ids.size:
                            raise ValueError("内轮廓超出图像")
                        label = np.bincount(ids).argmax()
                        region = labels == label
                        if label and 0.5 * seed.sum() < region.sum() < 1.5 * seed.sum():
                            fg[region] = 0
                        else:
                            fg[seed > 0] = 0
                if fg.sum() > 0.78 * coarse.sum():
                    coarse = fg
    return cv2.resize(coarse * 255, (w, h), interpolation=cv2.INTER_NEAREST)


def frame(tag, params, side):
    az, el, roll, cx, cy, magnification, focal = params
    a, b = np.deg2rad([az, el])
    right = np.array([np.cos(a), np.sin(a), 0.0])
    direction = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
    R = Rotation.from_euler("z", roll, degrees=True).as_matrix() @ np.stack(
        [right, np.cross(-direction, right), -direction]
    )
    f = np.exp(focal) * side
    K = np.array([[f, 0, cx * side], [0, f, cy * side], [0, 0, 1.0]])
    return Camera(tag, K, R, direction * np.exp(focal - magnification))


def boundary(mask):
    return (
        max(
            cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
            key=cv2.contourArea,
        )[:, 0].astype(float)
        + 0.5
    )


def raster_outline(body, cam, hw):
    data = (body, None, body.faces, np.zeros((len(body.vertices), 2)), None)
    depth, _ = project_mesh(data, cam, *hw)
    xy = boundary((depth < 1e4).astype("uint8"))
    xy = xy[:: max(1, len(xy) // 340)]
    d = depth[xy[:, 1].astype(int), xy[:, 0].astype(int)]
    xyz = (
        np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(cam.K).T * d[:, None]
    ) @ cam.R + cam.C
    return xy, xyz


def init_pose(body, entry, mask):
    size = max(mask.shape)
    obs = boundary(mask) / size
    p = np.array([*entry["pose"], 0.0, 0.0, 0.0, np.log(entry.get("focal", 1.25))])
    for _ in range(6):
        uv = frame("", p, 1).project(body.vertices)
        p[3:5] += (obs.min(0) + obs.max(0) - uv.min(0) - uv.max(0)) * 0.5
        p[5] += np.log(
            np.linalg.norm(np.ptp(obs, axis=0)) / np.linalg.norm(np.ptp(uv, axis=0))
        )
    return p


def align(body, tag, entry, mask, start=None, n=9):
    side = max(mask.shape)
    scale = 460 / side
    small = cv2.resize(mask, None, fx=scale, fy=scale)
    obs = boundary(small)
    tree = cKDTree(obs)
    anchor = init_pose(body, entry, mask)
    p = anchor.copy() if start is None else start.copy()
    # Regularize poorly observed parameters (yaw on a round body in particular).
    prior_sigma = np.array(
        [entry.get("yaw_sigma", 6.0), 8.0, 5.0, 0.034, 0.034, 0.08, 0.31]
    )
    # Refitting the surface moves the silhouette-derived bounds between passes.
    bounds = (anchor - 2.2 * prior_sigma, anchor + 2.2 * prior_sigma)
    p = np.clip(p, *bounds)
    landmarks = np.array(entry.get("landmarks", []), float).reshape(-1, 5)
    local = landmarks[:, :3] * body.extents * 0.5
    observed = landmarks[:, 3:] * (460 / 300)
    for _ in range(n):
        cur = frame(tag, p, 460)
        xy, xyz = raster_outline(body, cur, small.shape)
        near = tree.query(xy)[1]
        j = cKDTree(xy).query(obs[::5])[1]
        src = np.vstack([xyz, xyz[j]])
        dst = np.vstack([obs[near], obs[::5]])

        def loss(t, src=src, dst=dst):
            cam = frame(tag, t, 460)
            residual = cam.project(src) - dst
            reg = (t - anchor) / prior_sigma
            reproj = (cam.project(local) - observed) / max(1, len(local)) ** 0.5
            return np.r_[
                residual.ravel() / np.sqrt(len(src)), reg * 1.5, reproj.ravel() * 0.67
            ]

        q = least_squares(
            loss,
            p,
            max_nfev=6,
            bounds=bounds,
        ).x
        if np.linalg.norm((q - p) / prior_sigma) < 0.002:
            break
        p = q
    return p, frame(tag, p, side)


def controls(v, size):
    # Smooth vector field with compact trilinear weights over the entire solid.
    from scipy.sparse import coo_matrix

    u = np.clip((v / size + 0.5) * 4, 0, 3.999999)
    i = u.astype(int)
    f = u - i
    corners = np.indices((2, 2, 2)).reshape(3, 8).T
    ids = (i[:, None, :] + corners) @ [25, 5, 1]
    weights = np.where(corners[None, :, :], f[:, None, :], 1 - f[:, None, :]).prod(2)
    return coo_matrix(
        (weights.ravel(), (np.repeat(np.arange(len(v)), 8), ids.ravel())),
        shape=(len(v), 125),
    ).tocsr()


def update_surface(body, size, train, masks, flex):
    from scipy.sparse import eye, hstack, vstack
    from scipy.sparse.linalg import spsolve

    blocks = []
    targets = []
    err = []
    for name, cam in train.items():
        if name.startswith("v") and int(name[1:]) % 2:
            raise AssertionError("Validation frame in fit")
        mask = masks[name]
        w = max(mask.shape)
        xy, xyz = raster_outline(body, cam, mask.shape)
        d, idx = cKDTree(boundary(mask)).query(xy)
        dst = boundary(mask)[idx]
        err.append(np.mean(d) / w)
        # Convert silhouette error to a linearized reprojection constraint.
        jac = cam.K @ cam.R
        z = (xyz - cam.C) @ cam.R[2]
        a = controls(xyz, size)
        weight = np.sqrt(np.minimum(1, 0.013 * w / (d + 0.1)) / len(xy)) * (
            1.0 if name[0] == "p" else 0.58
        )
        for axis in range(2):
            deriv = (jac[axis] - xy[:, axis, None] * jac[2]) * (weight / z / w)[:, None]
            blocks.append(hstack([a.multiply(row[:, None]) for row in deriv.T]))
            targets.append((dst[:, axis] - xy[:, axis]) * weight / w)
    A = vstack(blocks).tocsr()
    # Penalize both displacement and bending to avoid copying outline noise.
    lap = np.diff(np.eye(5), 2, axis=0)
    reg = sum(
        np.kron(np.eye(5**i), np.kron(lap.T @ lap, np.eye(5 ** (2 - i))))
        for i in range(3)
    )
    from scipy.sparse import block_diag

    R = block_diag([reg] * 3, format="csr")
    if flex == 0:
        return body, float(np.mean(err)), 0.0
    displacement = spsolve(
        A.T @ A + (0.00043 * eye(375) + 0.00015 * R) * len(train) / flex,
        A.T @ np.concatenate(targets),
    )
    delta = controls(np.asarray(body.vertices), size) @ displacement.reshape(3, -1).T
    from export import geometry_check

    # Thin fins may fold before the average silhouette error increases.
    # Backtrack, retaining the last valid shape if no update is safe.
    for fraction in (0.85, 0.425, 0.21, 0.1, 0.04):
        candidate = trimesh.Trimesh(
            rescale(body.vertices + delta * fraction, size), body.faces, process=False
        )
        try:
            geometry_check(candidate, expected_handles=1 - body.euler_number // 2)
        except ValueError:
            continue
        return candidate, float(np.mean(err)), fraction
    return body, float(np.mean(err)), 0.0


def match_width_height(obj, guide):
    """Use only a declared independent aspect. Never infer orientation from field order."""
    w, h = obj.get("width_mm"), obj.get("height_mm")
    if not guide.get("check_width_height") or not w or not h:
        return obj
    ratio = np.asarray(guide.get("aspect_xyz"), float)
    if ratio.shape != (3,) or not np.isfinite(ratio).all() or min(ratio) <= 0:
        raise ValueError("自动核对宽高需要独立估计的 aspect_xyz")
    expected = ratio[0] / ratio[2]
    if abs(np.log((w / h) / expected)) >= np.log(2) and abs(
        np.log((h / w) / expected)
    ) <= np.log(1.20):
        return {**obj, "width_mm": h, "height_mm": w}
    return obj


def reconstruct_guided(inputs, work, cfg, guide):
    validate(guide, len(cfg["photos"]))
    cv2.setNumThreads(2)
    measured = match_width_height(cfg["measurements"], guide)
    if measured != cfg["measurements"]:
        cfg["axis_sources"] = {
            "width": "height_mm",
            "height": "width_mm",
            "depth": "depth_mm",
        }
        cfg["measurements"] = measured
    body, size = prior(guide, measured)
    part_id = body.vertex_attributes.get("part_id")
    cord = body.vertex_attributes.get("cord")
    (work / "rgb").mkdir()
    (work / "masks").mkdir()
    masks = {}
    entries = {}
    interpolation = {}
    tex = {}
    poses = {}
    photo_matches = {}
    cap = cv2.VideoCapture(str(inputs / cfg["video"]))

    def record(key, entry, im, test=False):
        if im is None:
            raise ValueError("无法解码标注帧 " + key)
        ratio = min(1.0, (1650 if key.startswith("p") else 960) / max(im.shape))
        im = cv2.resize(im, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        mask = segment(
            im, outline_seed(entry), entry.get("band", 5), entry.get("holes", [])
        )
        if not (0 < np.count_nonzero(mask) < mask.size):
            raise ValueError("没有有效的标注轮廓 " + key)
        for folder, img in (("rgb", im), ("masks", mask)):
            if not cv2.imwrite(str(work / folder / (key + ".png")), img):
                raise OSError("无法保存 " + key)
        if test:
            return
        entries[key] = entry
        masks[key] = mask
        if entry.get("weight", 1) > 0:
            tex[key] = entry.get("weight", 1)

    for entry in guide["views"]:
        if "photo" in entry:
            i = entry["photo"]
            key = f"p{i}"
            record(key, entry, cv2.imread(str(inputs / cfg["photos"][i - 1])))
            photo_matches[key] = {"method": cfg["geometry"] + "_silhouette"}
        else:
            j = entry["frame"]
            if j % 2:
                raise ValueError("视频标注请选偶数起始帧")
            cap.set(cv2.CAP_PROP_POS_FRAMES, j)
            keys = [f"v{i:04}" for i in range(j, j + 3)]
            for i, key in enumerate(keys):
                record(key, entry, cap.read()[1], test=i == 1)
                if i == 2:
                    tex.pop(key, None)
            interpolation[keys[1]] = [keys[0], keys[2]]
    cap.release()
    if not interpolation or not photo_matches or not tex:
        raise ValueError("标注至少需要一张照片、一段视频和一个纹理视角")
    print("[2/4] 以轮廓初始化位姿，联合优化各训练视角与三维控制网格")
    direct = body.copy()
    train = {}
    trace = []
    best = None
    for step in range(1 if guide.get("fixed_shape") else 6):
        for k, entry in entries.items():
            poses[k], train[k] = align(
                body, k, entry, masks[k], poses.get(k), 12 if step == 0 else 3
            )
        next_body, err, fraction = update_surface(
            body,
            size,
            train,
            masks,
            0 if guide.get("fixed_shape") else guide.get("flex", 1.0),
        )
        trace.append(
            {
                "iteration": step,
                "step_to_next": fraction,
                "mean_training_contour_distance_over_image": err,
            }
        )
        if best is None or err < best[0]:
            best = err, step, body, train.copy()
        body = next_body
    trace[-1].pop("step_to_next")
    _, iteration, optimized, cams = best
    print(
        f"训练轮廓相对误差 {trace[0]['mean_training_contour_distance_over_image']:.4%} → {best[0]:.4%}，选用第 {iteration} 轮"
    )
    cfg.update(
        camera_method=cfg["geometry"],
        fixed_shape=guide.get("fixed_shape", False),
        expected_handles=guide.get("expected_handles", 0),
        axis_dimensions=True,
        holdout=list(interpolation),
        texture_views=list(tex),
        texture_weights=tex,
        mirror=guide.get("mirror", []),
        uniform_light=guide.get("uniform_light", False),
        guide_notes=guide.get("notes", ""),
        pitch=guide.get("pitch", 0.42),
    )
    if "sculpt" in guide:
        from sculpt import refine as sculpt

        if part_id is not None or guide["appearance"].get("wrap"):
            raise ValueError("局部细化不适用依赖原有顶点索引的分区或周向贴图")
        direct = sculpt(direct, guide, work, tex)
        optimized = (
            direct if cfg["fixed_shape"] else sculpt(optimized, guide, work, tex)
        )
    atlas = uv_chart(direct, "direct")
    atlas.update({k.replace("direct", "optimized"): v for k, v in atlas.items()})
    atlas["optimized_vertices"] = optimized.vertices
    if cord is not None:
        atlas["cord"] = cord
    if part_id is not None:
        atlas["part_id"] = part_id
        cfg["part_count"] = len(guide["parts"])
    np.savez(work / "fit.npz", **atlas)
    from mesh import load_fit
    from print_alignment import align_print

    data = load_fit(atlas, "optimized", None, cfg)
    corrected = align_print(work, cams, cfg, data, interpolation)
    if "template" in guide:
        cfg["outline_family"] = guide["template"]["family"]
        if cfg["outline_family"] == "pleated":
            cfg["ring_count"] = len(guide["template"]["rings"])
    if "appearance" in guide:
        from wrap_texture import stage

        stage(inputs, work, cfg, guide["appearance"])
        profile = cfg["appearance"].get("transparent_profile", {})
        if "tare_g" in profile:
            from fill import liquid_level

            if "level" in profile or not guide.get("fixed_shape"):
                raise ValueError("按称重推算液位时请锁定瓶型并留空液位")
            measured = cfg["measurements"]
            if not measured.get("height_mm") or not measured.get("mass_g"):
                raise ValueError("推算液位需要高度和含瓶总质量")
            body_m = optimized.copy()
            body_m.apply_scale(measured["height_mm"] / 1000 / body_m.extents[2])
            profile["level"] = liquid_level(body_m, measured["mass_g"], profile)
        if guide["appearance"].get("align_panels"):
            from panel_alignment import refine

            changes = refine(work, cams, cfg, data, interpolation)
            write(work / "panel_alignment.json", changes)
            print(
                "相邻训练帧一致通过的印刷对齐组数",
                sum(m["accepted"] for m in changes.values()),
            )
    if cfg["geometry"] == "outline":
        # Reject a poor prior before texturing. Never tune on the withheld frames.
        scores = {}
        for key, cam in cams.items():
            actual = masks[key] > 127
            pred = project_mesh(data, cam, *actual.shape)[0] < 1e4
            scores[key] = float((pred & actual).sum() / max(1, (pred | actual).sum()))
        write(work / "training_iou.json", scores)
        if (
            np.median(list(scores.values())) < 0.84
            or min(v for k, v in scores.items() if k.startswith("p")) < 0.70
        ):
            raise ValueError("自动形状与训练轮廓不一致，请补充清晰的正面和侧面视角")
    print("经印刷或局部纹理匹配校正的训练帧数", len(corrected))
    write(
        work / "trace.json",
        {"steps": trace, "selected": iteration, "feature_alignment": corrected},
    )
    write(
        work / "calibration.json",
        {
            "training_names": list(cams),
            "step": 2,
            "interpolation": interpolation,
            "alignment": None,
            "photo_matches": photo_matches,
            "excluded_photos": [
                f"p{i + 1}"
                for i in range(len(cfg["photos"]))
                if f"p{i + 1}" not in photo_matches
            ],
            "camera_method": cfg["geometry"],
        },
    )
    for k, (a, b) in interpolation.items():
        cams[k] = interpolate(cams[a], cams[b], 0.5, k)
    np.savez(
        work / "scene.npz",
        names=list(cams),
        K=[v.K for v in cams.values()],
        C=[v.C for v in cams.values()],
        R=[v.R for v in cams.values()],
        xyz=np.zeros((0, 3)),
        tip=np.zeros(3),
    )


def validate(guide, photo_count):
    """Reject malformed or overlapping clips before any frame can enter both splits."""
    if type(guide.get("fixed_shape", False)) is not bool:
        raise ValueError("fixed_shape 应为布尔值")
    if sum(bool(guide.get(k)) for k in ("sections", "parts", "template")) != 1:
        raise ValueError("请选择一种形状提示，sections、parts 或 template")
    if guide.get("template", {}).get("cords"):
        if guide.get("sculpt"):
            raise ValueError("细绳材质需要保留原始顶点")
        rgb = np.asarray(guide.get("appearance", {}).get("cord_rgb"), float)
        if rgb.shape != (3,) or not ((rgb >= 0) & (rgb <= 255)).all():
            raise ValueError("请在 appearance.cord_rgb 指定三个 0 至 255 的绳线颜色分量")
    if guide.get("axis", "z") not in ("z", "x") or not 0 < guide.get("flex", 1) <= 10:
        raise ValueError("请检查轴方向及形变权重")
    if not set(guide.get("mirror", [])) <= {0, 1, 2}:
        raise ValueError("镜像轴必须为 0、1 或 2")
    if "sections" in guide:
        rows = np.asarray(guide["sections"], float)
        if (
            rows.ndim != 2
            or rows.shape[0] < 2
            or rows.shape[1] not in (2, 4)
            or not np.isfinite(rows).all()
            or rows[:, 1:].min() <= 0
            or rows[-1, 0] <= rows[0, 0]
            or (rows.shape[1] == 4 and rows[:, 3].max() > 1)
        ):
            raise ValueError("截面请沿轴顺序给出，半径和圆角比例都必须为正")
    if "parts" in guide:
        for center, radius, exponent, smooth in guide["parts"]:
            if (
                len(center) != 3
                or len(radius) != 3
                or min(radius) <= 0
                or smooth <= 0
                or exponent <= 0
            ):
                raise ValueError("形体中心和半径应为三元组，半径、指数及平滑系数为正数")
    clips = set()
    photos = set()
    for e in guide.get("views", []):
        if ("photo" in e) == ("frame" in e):
            raise ValueError("每个视角请用 photo 或 frame 标明来源")
        if "frame" in e:
            i = e["frame"]
            if type(i) is not int or i < 0 or i % 2 or set(range(i, i + 3)) & clips:
                raise ValueError("请选择互不重叠的三帧片段，起始帧为非负偶数")
            clips.update(range(i, i + 3))
        else:
            i = e["photo"]
            if type(i) is not int or not 1 <= i <= photo_count or i in photos:
                raise ValueError("照片索引越界或重复")
            photos.add(i)
        xy = outline_seed(e)
        if (
            len(xy) < 4
            or len(xy) % 2
            or len(e.get("pose", [])) != 3
            or e.get("weight", 1) < 0
            or e.get("band", 5) < 0
            or e.get("focal", 1.25) <= 0
            or e.get("yaw_sigma", 6) <= 0
            or any(len(lm) != 5 for lm in e.get("landmarks", []))
        ):
            raise ValueError("请检查视角、轮廓与权重提示")
    if not clips or not photos:
        raise ValueError("标注至少需要一张照片和一段视频")
