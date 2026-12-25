"""Outline-only camera initialization and thin wall/sheet geometry.

Views need not form a continuous path. The two surface families have different
topology from a filled visual hull, including fully modelled back faces.
"""

import cv2
import numpy as np
import trimesh
from guided import frame, rescale
from mesh import project_mesh

# layer_color uses these ring counts for the high-resolution UV interpolation.
SHEET_STEPS = 33
EDGE_STEPS = 5
SHEET_RINGS = SHEET_STEPS * 2 + EDGE_STEPS
VESSEL_RINGS = 36


def lathe(rows, ends, size):
    """Connect corresponding rings from the underside to the upper face."""
    steps, n, _ = rows.shape
    ids = np.arange((steps - 1) * n)
    right = ids - ids % n + (ids + 1) % n
    last = (steps - 1) * n
    j = np.arange(n)
    faces = np.vstack(
        [
            np.c_[ids, right, right + n],
            np.c_[ids, right + n, ids + n],
            np.c_[j * 0 + last + n, (j + 1) % n, j],
            np.c_[j * 0 + last + n + 1, j + last, (j + 1) % n + last],
        ]
    )
    vertices = np.vstack((rows.reshape(-1, 3), ends))
    return trimesh.Trimesh(rescale(vertices, size), faces, process=False)


def sheet(size, spec, low=False):
    # A bent sheet has a small local thickness distinct from the bounding height.
    n, m = (56, 9) if low else (156, SHEET_STEPS)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ratio = spec["thickness"]
    bend = spec["bend"]
    radius = np.linspace(0.04, 0.983, m)
    edge = np.linspace(-np.pi / 2, np.pi / 2, EDGE_STEPS)
    r = np.r_[radius, 0.988 + 0.012 * np.cos(edge), radius[::-1]][:, None]
    z = 0.5 * ratio * np.r_[-np.ones(m), np.sin(edge), np.ones(m)][:, None]
    x = r * np.cos(t)
    y = r * np.sin(t)
    # Ruled, elliptic and saddle profiles share the same meshing code.
    z = z + (1 - ratio) * (bend * y**2 - (1 - abs(bend)) * x**2)
    return lathe(
        np.stack([x, y, z], axis=-1), [[0, 0, -ratio / 2], [0, 0, ratio / 2]], size
    )


def vessel(size, spec, low=False):
    base, opening = spec["base"], spec["opening"]
    folds = spec["flutes"]
    thickness = spec["wall"]
    n = 64 if low else max(128, folds * 10)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    channels = (0.5 + 0.5 * np.cos(t * folds)) ** 4 if folds else t * 0

    def ring(r, h, amp=0):
        k = r - amp * channels
        return np.column_stack((k * np.cos(t), k * np.sin(t), h + 0 * t))

    rows = [ring(base * u, -1) for u in (0.16, 0.42, 0.7, 0.94)]

    def side(h, dr=0):
        u = (h + 1) / 2
        return ring(
            base * (1 - u) + opening * u + dr, h, (0.008 + 0.010 * u) if folds else 0
        )

    rows += [side(h) for h in np.linspace(-1, 1 - thickness, 12)]
    rows += [
        ring(0.5 * (1 + opening), 1 - thickness, 0.01),
        ring(1, 1 - thickness, 0.021),
        ring(1, 1, 0.021),
        ring(0.5 * (1 + opening), 1, 0.01),
    ]
    rows += [side(h, -thickness) for h in np.linspace(1, -1 + 2 * thickness, 12)]
    rows += [
        ring((base - thickness) * u, -1 + 2 * thickness)
        for u in (0.93, 0.72, 0.43, 0.19)
    ]
    assert len(rows) == VESSEL_RINGS
    return lathe(np.array(rows), [[0, 0, -1], [0, 0, -1 + 2 * thickness]], size)


def pleated(size, spec):
    """Section loft with periodic changes in radius and height, including folds."""
    rows = spec.get("rings", [])
    if len(rows) < 2:
        raise ValueError("至少需要两个截面")
    for row in rows:
        if (
            len(row) not in (2, 6)
            or not np.isfinite(row).all()
            or row[1] <= 0
            or (
                len(row) == 6
                and (
                    type(row[2]) is not int
                    or not 1 <= row[2] <= 64
                    or abs(row[3]) >= row[1]
                )
            )
        ):
            raise ValueError(
                "截面为 [高度, 半径]，可追加 [周期数, 径向振幅, 高度振幅, 相位角]"
            )
    n = max(128, max((r[2] * 8 for r in rows if len(r) == 6), default=0))
    angle = np.arange(n) * 2 * np.pi / n
    rings = []
    for z, r, *terms in rows:
        if terms:
            count, dr, dz, phase = terms
            wave = (2 / np.pi) * np.arcsin(np.cos(count * (angle - np.deg2rad(phase))))
            z, r = z + dz * wave, r + dr * wave
        rings.append(
            np.c_[r * np.cos(angle), r * np.sin(angle), np.broadcast_to(z, angle.shape)]
        )
    return lathe(np.asarray(rings), [[0, 0, rows[0][0]], [0, 0, rows[-1][0]]], size)


def build(size, spec, low=False):
    if spec.get("family") == "roll":
        from folds import rolled_strip

        return rolled_strip(spec)
    if spec.get("family") == "pleated_shell":
        from folds import pleated_shell

        return pleated_shell(spec)
    if spec.get("family") == "compressed_seams":
        from folds import compressed_seams

        return compressed_seams(spec)
    if spec.get("family") == "assembly":
        from assembly import build as assemble

        return assemble(spec)
    if spec.get("family") == "loft":
        from assembly import loft

        return loft(spec)
    if spec.get("family") == "pleated":
        return pleated(size, spec)
    if spec.get("family") == "profile":
        from profile_solid import build_profile

        return build_profile(spec)
    if (
        spec.get("family") == "sheet"
        and 0 < spec.get("thickness", 0) < 0.5
        and abs(spec.get("bend", 2)) <= 1
    ):
        return sheet(size, spec, low)
    if (
        spec.get("family") == "vessel"
        and 0.15 < spec.get("base", 0) < spec.get("opening", 0) < 0.96
        and 0.001 < spec.get("wall", 0) < 0.1
        and type(spec.get("flutes")) is int
        and 0 <= spec["flutes"] <= 96
    ):
        return vessel(size, spec, low)
    raise ValueError("请检查轮廓族及薄壁参数")


def orientation(mask):
    m = cv2.moments(mask, binaryImage=True)
    return np.rad2deg(0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))


def standard(mask, angle, side=48):
    # Align principal axes, then normalize translation and isotropic scale.
    xy = cv2.findNonZero(mask).reshape(-1, 2).astype("f")
    mat = cv2.getRotationMatrix2D((0, 0), angle, 1)
    pts = xy @ mat[:, :2].T
    mat[:, :2] *= (side - 4) / max(1, np.ptp(pts, 0).max())
    # Use the rotated box center, as oblique silhouettes can be asymmetric.
    mat[:, 2] = 0.5 * (side - 1) - (pts.min(0) + pts.max(0)) * 0.5 * (side - 4) / max(
        1, np.ptp(pts, 0).max()
    )
    sm = cv2.warpAffine(mask, mat, (side, side))
    return cv2.GaussianBlur(sm.astype("f") / 255, (3, 3), 0.6).ravel()


class Gallery:
    """Render a coarse bank once. Compare all views in batches on the CPU."""

    def __init__(self, size, spec):
        model = build(size, spec, True)
        data = (model, None, model.faces, np.zeros((len(model.vertices), 2)), None)
        masks = []
        self.angles = []
        cyl = spec["family"] == "vessel"
        for az in [0] if cyl else range(0, 180, 12):
            for el in range(-90, 91, 5) if cyl else range(-90, 91, 6):
                cam = frame(
                    "", np.r_[az, el, 0, 0.5, 0.5, np.log(0.357), np.log(1.6)], 100
                )
                d, _ = project_mesh(data, cam, 100, 100)
                im = (d < 1e4).astype("uint8") * 255
                phi = orientation(im)
                target = standard(im, phi)
                masks.extend([target, target[::-1]])
                self.angles.extend([[az, el, -phi], [az, el, 180 - phi]])
        self.images = np.stack(masks)
        self.areas = self.images.sum(1)
        self.angles = np.array(self.angles)

    def match(self, regions):
        angles = np.array([orientation(m) for m in regions])
        masks = np.stack([standard(m, a) for m, a in zip(regions, angles)])
        cross = masks @ self.images.T
        scores = cross / (self.areas + masks.sum(1)[:, None] - cross).clip(1.0)
        return angles, scores
