"""Conditional small-deflection diametral compliance of a tapered, open shell.

Lengths in mm, forces in N. Plane-stress membranes plus discrete dihedral springs.
The closed end is clamped to represent a stiff base. The two contact patches
receive equal opposite forces. This is a surrogate, not a full cup contact solve.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def wall(mesh):
    # Measure both contours in horizontal slices away from the rolled rim.
    zmin, zmax = mesh.bounds[:, 2]
    length = (zmax - zmin) * 1000.0
    rows = []
    for q in np.linspace(0.14, 0.76, 9):
        plane = mesh.section([0, 0, 1], [0, 0, zmin + q * (zmax - zmin)])
        if plane is None or len(plane.discrete) != 2:
            raise ValueError("双层杯壁截面不完整")
        radii = []
        for ring in plane.discrete:
            r = 1000 * np.linalg.norm(ring[:, :2] - mesh.bounds.mean(0)[:2], axis=1)
            if np.ptp(r) > 0.03 * r.mean():
                raise ValueError("薄壳模板仅适用于圆截面")
            radii.append(np.median(r))
        rows.append([q, np.mean(radii), abs(radii[1] - radii[0])])
    z, r, t = np.array(rows).T
    slope, offset = np.polyfit(z, r, 1)
    if (
        np.max(abs(r - slope * z - offset)) > 0.02 * r.mean()
        or not 0 < t.min() <= t.max() < 0.06 * r.min()
    ):
        raise ValueError("不符合均匀锥壳假设")
    return {
        "r0": float(offset),
        "r1": float(offset + slope),
        "length": float(length),
        "thickness": float(np.median(t)),
    }


def compliance(r0, r1, length, thickness, nu, axial_fraction, patch_mm, n=72):
    """Relative motion per N at unit modulus (1 MPa), averaged with the load weights."""
    if (
        n % 2
        or n < 16
        or min(r0, r1, length, thickness, patch_mm) <= 0
        or not 0 < axial_fraction < 1
        or not 0 <= nu < 0.5
    ):
        raise ValueError("壳体参数无效")
    nz = max(8, round(n * length / (np.pi * (r0 + r1))))
    a, z = np.meshgrid(2 * np.pi * np.arange(n) / n, np.linspace(0, 1, nz + 1))
    r = r0 + (r1 - r0) * z
    V = np.stack([r * np.cos(a), r * np.sin(a), z * length], axis=-1).reshape(-1, 3)
    i = np.arange(nz * n)
    j = i + 1 - n * ((i + 1) % n == 0)
    tri = np.vstack((np.c_[i, j, i + n], np.c_[j, j + n, i + n]))
    x, y, w = V[tri].transpose(1, 0, 2)

    def norm(v):
        return np.linalg.norm(v, axis=1)

    def dot(a, b):
        return np.sum(a * b, axis=1)

    e = y - x
    length_e = norm(e)
    area = norm(np.cross(e, w - x)) * 0.5
    u = e / length_e[:, None]
    normal = np.cross(e, w - x) / (2 * area[:, None])
    v = np.cross(normal, u)
    a1 = dot(w - x, u)
    a2 = dot(w - x, v)
    gx = np.c_[-1 / length_e, 1 / length_e, np.zeros_like(a1)]
    gy = np.c_[(a1 / length_e - 1) / a2, -a1 / length_e / a2, 1 / a2]

    def outer(g, axis):
        return (g[:, :, None] * axis[:, None, :]).reshape(-1, 9)

    B = np.stack([outer(gx, u), outer(gy, v), outer(gy, u) + outer(gx, v)], axis=1)
    C = (
        thickness
        / (1 - nu**2)
        * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    )

    def assemble(nodes, k):
        dofs = (nodes[:, :, None] * 3 + np.arange(3)).reshape(len(nodes), -1)
        row = np.broadcast_to(dofs[:, :, None], k.shape)
        col = np.broadcast_to(dofs[:, None, :], k.shape)
        return coo_matrix(
            (k.ravel(), (row.ravel(), col.ravel())), shape=(V.size, V.size)
        ).tocsc()

    K = assemble(tri, (B.transpose(0, 2, 1) @ C @ B) * area[:, None, None])
    edges = np.concatenate([np.roll(tri, k, axis=1) for k in range(3)])
    adj = np.tile(np.arange(len(tri)), 3)
    keys = np.sort(edges[:, :2], axis=1)
    order = np.lexsort(keys.T)
    first = np.flatnonzero(np.all(np.diff(keys[order], axis=0) == 0, axis=1))
    l, h = order[first], order[first + 1]
    nodes = np.c_[edges[l], edges[h, 2]]
    p, q = V[nodes[:, 0]], V[nodes[:, 1]]
    ll = norm(q - p)
    # Normal displacement of the opposite vertex relative to the shared edge,
    # divided by the triangle altitude, is the linearized change of face angle.
    slope = np.zeros((len(l), 4, 3))
    for index, k in [(l, 2), (h, 3)]:
        t = dot(V[nodes[:, k]] - p, q - p) / ll**2
        grad = normal[adj[index]] * (ll / (2 * area[adj[index]]))[:, None]
        slope[:, k] = grad
        slope[:, 0] -= grad * (1 - t[:, None])
        slope[:, 1] -= grad * t[:, None]
    D = thickness**3 / (12 * (1 - nu**2))
    spring = D * ll**2 / (area[adj[l]] + area[adj[h]])
    g = slope.reshape(len(l), 12)
    K += assemble(nodes, spring[:, None, None] * g[:, :, None] * g[:, None, :])
    force = np.zeros_like(V)
    sigma = patch_mm / 2
    for side in [1, -1]:
        dist2 = V[:, 1] ** 2 + (V[:, 2] - axial_fraction * length) ** 2
        weights = np.exp(-0.5 * dist2 / sigma**2) * (side * V[:, 0] > 0)
        force[:, 0] -= side * weights / weights.sum()
    f = force.ravel()[3 * n :]
    c = float(f @ spsolve(K[3 * n :, 3 * n :], f))
    if not np.isfinite(c) or c <= 0:
        raise ValueError("薄壳刚度无效")
    return c


def fit_window(cycles, grid):
    """Common preload selected from the fit cycles, never from the held-out roll."""
    fit = [c for c in cycles if c["role"] == "fit" and "excluded" not in c]
    if not fit:
        raise ValueError("缺少薄壳拟合轮")
    minimum = max(c["xy"][0][1] + c["zero_std_N"] for c in fit)
    grid = grid[grid >= minimum]
    if len(grid) < 5:
        raise ValueError("壳体调位后共同载荷不足")

    def measure(c):
        x, y = np.array(c["xy"]).T
        if y[0] >= grid[0] or y[-1] < grid[-1] or c["zero_std_N"] * 3 >= grid[0]:
            raise ValueError("未覆盖共享载荷")
        knots, idx = np.unique(y, return_index=True)
        pos = np.interp(grid, knots, x[idx])
        if ((x >= pos[0]) & (x <= pos[-1])).sum() < 3:
            raise ValueError("行程采样不足")
        return pos - pos[0]

    train = np.array([measure(c) for c in fit])
    test = next(
        (measure(c) for c in cycles if c["role"] == "test" and "excluded" not in c),
        None,
    )
    return grid, train, test


def identify(r, bank):
    from .assets import geometry
    from .press_shared import LOADS, matched_controls, test_mae

    mesh = geometry(r["name"])[1]
    cfg = r["setup"]["shell"]
    params = wall(mesh)
    grid, train, test = fit_window(r["cycles"], LOADS)
    refs = matched_controls(r, bank)
    if len(refs) < 2:
        raise ValueError("薄壳侧压需要同条件的手指参考")

    def correction(ref):
        h = np.median(list(ref.values()), 0)[-len(grid) :]
        return h - h[0]

    hand = correction(refs)
    nu = r["nu_assumed"]
    base = compliance(**params, nu=nu, **cfg)
    delta = grid - grid[0]

    def fit(h, c=base, curves=train):
        slope = float(np.median((curves - h) @ delta / (delta @ delta)))
        if slope <= 0:
            raise ValueError("校正后未分辨出壳体形变")
        return c * 1e6 / slope, delta * slope + h

    E, pred = fit(hand)
    zero, nohand = fit(hand * 0)
    values = [
        fit(correction({k: v for k, v in refs.items() if k != skip}))[0]
        for skip in refs
    ]
    sensitivity = []
    for key, variants in [
        ("nu", r.get("nu_range") or []),
        ("axial_fraction", [cfg["axial_fraction"] + i for i in (-0.10, 0.10)]),
        ("thickness", [params["thickness"] * s for s in (0.8, 1.2)]),
    ]:
        for value in variants:
            if key == "axial_fraction" and not 0 < value < 1:
                continue
            c = compliance(**{**params, **cfg, "nu": nu, key: value})
            sensitivity.append({key: value, "E_candidate_Pa": fit(hand, c)[0]})
    r["summary"].update(
        E_candidate_Pa=E,
        E_no_correction_Pa=zero,
        n_controls=len(refs),
        E_fit_cycles=len(train),
        E_fit_mae_mm=float(np.mean(abs(train - pred))),
        E_test_mae_mm=test_mae(pred, test),
        repeat_test_mae_mm=test_mae(train.mean(0), test),
        no_correction_test_mae_mm=test_mae(nohand, test),
        E_control_min_Pa=min(values),
        E_control_max_Pa=max(values),
        E_status="equivalent_shell",
        E_confidence="low",
        E_load_range_N=grid[[0, -1]].tolist(),
    )
    r["indentation"] = {
        "load_N": grid.tolist(),
        "controls": list(refs),
        "hand_mm": hand.tolist(),
        "train_mm": train.tolist(),
        "predicted_mm": pred.tolist(),
        "test_mm": None if test is None else test.tolist(),
        "shell_mm": params,
        "shell_sensitivity": sensitivity,
        "unit_compliance_mm_N_at_1MPa": base,
        "flags": [
            "横放侧压，以杯底约束和对径受力近似支撑",
            "厚度取重建截面，压点和 ν 为假设。只用于该几何的等效响应，不能当作塑料本征模量",
        ],
    }
