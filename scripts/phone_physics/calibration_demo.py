"""Generate a synthetic instrument check. This never creates real captures."""

import csv
from itertools import permutations

import numpy as np
from scipy.sparse.linalg import spsolve

from .elastic import stiffness
from .harness import reserve
from .material_trials import AXIAL, SLIDE
from .records import write


def coupon(E, nu, side, strain):
    """Forward solve: 4³ cells, 384 linear tetrahedra, freely expanding faces.

    Symmetry planes restrain the normal DOF only. Prescribe top displacement,
    sum reactions and read transverse displacement from the calculated field.
    """
    dim = 5
    shape = (dim,) * 3
    xyz = np.indices(shape).reshape(3, -1).T
    t = []
    for axis in permutations(range(3)):
        offsets = np.cumsum(
            np.vstack((np.zeros(3, dtype=int), np.eye(3, dtype=int)[list(axis)])),
            axis=0,
        )
        cells = xyz[(xyz < dim - 1).all(1)]
        t.extend(np.ravel_multi_index((cells[:, None] + offsets).T, shape).T)
    scale = side * 1e-3
    K, volume = stiffness(xyz * scale / (dim - 1), np.array(t), nu)
    if not np.isclose(volume, scale**3, atol=1e-14):
        raise ValueError("试样网格异常")
    K *= E
    u = np.zeros_like(xyz, dtype=float)
    top = xyz[:, 2] == dim - 1
    u[top, 2] = -scale
    free = xyz > 0
    free[top, 2] = False
    f = free.ravel()
    u[free] = spsolve(K[f, :][:, f], -(K @ u.ravel())[f])
    load = -(K @ u.ravel()).reshape(-1, 3)[top, 2].sum()
    stretch = u[xyz[:, 0] == dim - 1, 0].mean() * 1e3
    return load * strain, side * (1 - strain), side + stretch * strain


def generate(folder):
    rng = np.random.default_rng(25)
    t = np.arange(120) / 100
    truth = {
        "finger": {"mu_s": 0.68, "mu_k": 0.49},
        "support": {"mu_s": 0.41, "mu_k": 0.28},
        "uniaxial": {"E_Pa": 175000.0, "nu": 0.34},
    }
    sets = []
    for kind, target in truth.items():
        elastic = kind == "uniaxial"
        spec = {
            "mode": kind,
            "setup": "synthetic",
            "force_error_N": 0.004,
            "position_error_mm": 0.002,
            "verified": True,
            "trials": [],
        }
        if not elastic:
            spec["normal_error_deg"] = 0.5
        for i in range(5):
            key = f"{kind}-{i+1}"
            file = folder / (key + ".csv")
            row = {"id": key, "file": file.name, "split": "fit" if i < 3 else "check"}
            if elastic:
                side = 20 + i
                row.update(area_mm2=side**2, area_error_mm2=1)
                force, length, width = coupon(
                    target["E_Pa"], target["nu"], side, t / t[-1] * (0.03 + 0.002 * i)
                )
            else:
                normal = np.full_like(t, 1.5 + 0.35 * i)
                friction = np.where(t < 0.50, target["mu_s"] * t / 0.49, target["mu_k"])
                slip = np.maximum(0, t - 0.49) * (9 + i)
            data = np.column_stack(
                (t, force, length, width)
                if elastic
                else (t, normal, normal * friction, slip)
            )
            data[:, 1:] += rng.uniform(-1, 1, (len(t), 3)) * (
                [0.001, 0.001, 0.001] if elastic else [0.002, 0.002, 0.001]
            )
            with file.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(AXIAL if elastic else SLIDE)
                w.writerows(data)
            spec["trials"].append(row)
        sets.append(spec)
    write(folder / "truth.json", truth)
    write(folder / "trials.json", {"object": "synthetic_bench", "sets": sets})
    return truth


if __name__ == "__main__":
    folder = reserve("synthetic_bench")
    generate(folder)
    print(f"./identify_physics calibrate --trials {folder/'trials.json'}")
