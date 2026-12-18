"""Optional CPU sparse bundle adjustment for texture-rich orbits."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from registration import load_groups, support, unit
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def images(work, keys):
    from capture import clean_mask, enhance

    for key in sorted(keys):
        kind = "photo" if key.startswith("p") else "video"
        folder = work / "sfm" / kind
        interior = work / "interior" / kind
        folder.mkdir(exist_ok=True, parents=True)
        interior.mkdir(exist_ok=True, parents=True)
        rgb = cv2.imread(str(work / f"rgb/{key}.png"))
        mask = cv2.imread(str(work / f"masks/{key}.png"), 0)
        mask = clean_mask(cv2.erode(mask, np.ones((19, 19), np.uint8)))
        if not (
            cv2.imwrite(str(folder / f"{key}.png"), enhance(rgb))
            and cv2.imwrite(str(interior / f"{key}.png.png"), mask)
        ):
            raise OSError(key)


def canonicalize(work, cams, coarse, cloud, primary):
    """Derive an upright frame from the motion estimate, then fit a shape tensor."""
    common = sorted(primary & cams.keys())
    R = Rotation.align_vectors(
        np.vstack([coarse[k].R for k in common]), np.vstack([cams[k].R for k in common])
    )[0].as_matrix()
    up = R[2]
    planes = [support(c, work, 64) for c in cams.values()]
    n = np.vstack(planes)
    lim = np.concatenate([p @ c.C for p, c in zip(planes, cams.values())])
    x, y, z = n.T
    design = np.stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z], axis=1)
    q = least_squares(
        lambda v: design @ v[:6] - (lim - n @ v[6:]) ** 2,
        np.r_[np.ones(3), np.zeros(6)],
        loss="soft_l1",
        f_scale=0.07,
    ).x
    xx, yy, zz, xy, xz, yz = q[:6]
    tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    eig, vec = np.linalg.eigh(tensor)
    if eig.min() < 0.15 or eig.max() > 3 or np.linalg.norm(q[6:]) > 0.4:
        raise ValueError("Unreliable SfM normalization")
    # Snap to the closest principal axis only when it is well constrained.
    similarity = vec.T @ up
    j = np.argmax(abs(similarity))
    if abs(similarity[j]) > 0.92 and min(abs(np.delete(eig, j) - eig[j])) > 0.08:
        up = vec[:, j] * np.sign(similarity[j])
    y = unit(np.cross(up, R[0]))
    basis = np.stack([np.cross(y, up), y, up])
    points = (cloud - q[6:]) @ basis.T
    r = np.linalg.norm(points, axis=1)
    points = points[(r > 0.36) & (r < 1.45)]
    if len(points) < 200:
        raise ValueError("Too few sparse points")
    radii = np.sqrt((basis @ tensor @ basis.T).diagonal())
    radii[:2] = np.mean(radii[:2])
    return {k: c.change(q[6:], 1, basis) for k, c in cams.items()}, points, radii


def recover(work, coarse, primary):
    models, groups, clouds, _, _, R, offset, scale = load_groups(
        work, {"top_tip": primary}
    )
    cams = groups[0].copy()
    cloud = clouds[0]
    if len(groups) > 1:
        counts = [
            {Path(im.name).stem: im.num_points3D for im in m.images.values()}
            for m in models
        ]
        for key, c in groups[1].items():
            if key not in cams or counts[1][key] > counts[0][key]:
                cams[key] = c.change(-R.T @ offset / scale, 1 / scale, R)
        cloud = np.vstack([cloud, clouds[1] @ R.T * scale + offset])
    missing = set(coarse) - set(cams)
    if missing:
        raise ValueError(f"SfM incomplete, missing {sorted(missing)}")
    error = max(m.compute_mean_reprojection_error() for m in models)
    if error > 2 or not np.isfinite(error):
        raise ValueError("High SfM residual")
    return canonicalize(work, cams, coarse, cloud, primary)


def refine(work, cams, primary):
    # Isolate the optional native mapper from the outer reconstruction job.
    with (work / "sfm.log").open("w") as log:
        subprocess.run(
            [sys.executable, __file__, str(work), *sorted(cams)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return recover(work, cams, primary)


if __name__ == "__main__":
    from capture import map_train

    work = Path(sys.argv[1])
    images(work, sys.argv[2:])
    map_train(work)
