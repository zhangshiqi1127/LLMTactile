"""Use Genesis for free-body integration and a custom compliant fingertip contact law."""

import sys
from pathlib import Path

import numpy as np

from .kernel import wrench
from .motion import ARM_JOINTS, HAND_JOINTS, LAYOUT


def run(
    mesh,
    mass,
    tracks,
    joints,
    times,
    configs,
    which,
    dt=0.001,
    *,
    rotations=False,
    efforts=None,
):
    import genesis as gs
    import trimesh
    from scipy.interpolate import interp1d

    gs.init(backend=gs.cpu, logging_level="error")
    # Native hard contacts would double count the pad and table forces.
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt),
        rigid_options=gs.options.RigidOptions(
            enable_collision=False, enable_joint_limit=False
        ),
        show_viewer=False,
    )
    hand = scene.add_entity(
        gs.morphs.URDF(
            file=str(LAYOUT.with_name("ur7e_xhand.urdf")),
            fixed=True,
            pos=(0, 0, 0.2),
            merge_fixed_links=True,
            links_to_keep=["right_hand_link", "tool0"],
        )
    )
    vol = trimesh.load(mesh, force="mesh").convex_hull.volume
    oriented = np.shape(configs)[1] == 19
    obj = scene.add_entity(
        gs.morphs.Mesh(
            file=str(mesh), convexify=True, **({"align": False} if oriented else {})
        ),
        material=gs.materials.Rigid(rho=mass / vol),
    )
    configs = np.ascontiguousarray(configs, float)
    nb = len(configs)
    scene.build(n_envs=nb)
    ids = [hand.get_joint(n).dofs_idx_local[0] for n in ARM_JOINTS + HAND_JOINTS]
    obj.set_mass(mass)
    if not np.allclose(obj.get_mass().numpy(), mass, rtol=0.001):
        raise ValueError("质量校验失败")
    origin = np.c_[configs[:, 6:8], configs[:, 15 if oriented else 1] + 0.2]
    obj.set_pos(origin.copy(), relative=False)
    if oriented:
        obj.set_quat(configs[:, 11:15].copy(), relative=False)
        if not np.allclose(
            obj.get_pos(relative=True).numpy(), origin, atol=1e-6
        ) or not np.allclose(
            abs(
                np.sum(obj.get_quat(relative=True).numpy() * configs[:, 11:15], axis=1)
            ),
            1,
            atol=1e-6,
        ):
            raise ValueError("Genesis 和网格的初始位姿不一致")
    t = np.arange(0, max(x[-1] for x in times) + dt, dt)
    q = np.stack(
        [
            interp1d(ts, x, axis=0, bounds_error=False, fill_value=(x[0], x[-1]))(t)
            for ts, x in zip(times, joints, strict=True)
        ],
        axis=1,
    )
    # Linear interpolation of taxel world positions between recorded FK samples.
    index = np.stack([np.interp(t, ts, np.arange(len(ts))) for ts in times], axis=1)
    offsets = np.cumsum([0] + [len(ts) for ts in times[:-1]])
    x = np.concatenate(tracks)

    def cloud(i):
        j = index[i].astype(int)
        k = j + offsets
        p = x[k] + (index[i] - j)[:, None, None, None] * (
            x[np.minimum(k + 1, len(x) - 1)] - x[k]
        )
        return np.ascontiguousarray(p[which], float)

    if efforts is None:
        efforts = [np.full(len(times[j]), -1.0) for j in which]
    budgets = np.stack(
        [
            np.interp(t, times[j], limit)
            for j, limit in zip(which, efforts, strict=True)
        ],
        axis=1,
    )
    memory = np.zeros((nb, 3, 6))
    extra = np.zeros((nb, 3, 2))
    out = np.zeros((len(t), nb, 13 if oriented else (9 if rotations else 5)))
    # The contact law uses the same authored orientation as the renderer.
    if rotations or oriented:
        out[0, :, 5:9] = obj.get_quat(relative=False).numpy()
    out[0, :, :3] = origin
    a = cloud(0)
    print("Genesis", nb, "trials", len(t), "steps", flush=True)
    for i in range(len(t) - 1):
        hand.set_dofs_position(q[i, which], ids, zero_velocity=True)
        b = cloud(i + 1)
        state = np.ascontiguousarray(
            np.concatenate(
                [
                    out[i, :, :3],
                    obj.get_vel(relative=False).numpy(),
                    obj.get_ang().numpy(),
                ],
                axis=1,
            )
        )
        rot = np.ascontiguousarray(out[i, :, 5:9]) if oriented else None
        f = wrench(dt, configs, state, memory, a, b, budgets[i], rot, extra)
        if oriented:
            out[i + 1, :, 9:11] = extra[:, :2, 1] * 1000
            out[i + 1, :, 11:13] = extra[:, :2, 0]
        obj.base_link.apply_external_wrench(
            force=f[:, :3].copy(),
            torque=f[:, 3:6].copy(),
            ref=gs.link_ref_frame.link_origin
            if oriented
            else gs.link_ref_frame.link_COM,
        )
        scene.step()
        out[i + 1, :, :3] = obj.get_pos(relative=False).numpy()
        out[i + 1, :, 3:5] = f[:, 6:]
        if rotations or oriented:
            out[i + 1, :, 5:9] = obj.get_quat(relative=False).numpy()
        a = b
    if not np.isfinite(out).all():
        raise ValueError("Genesis 动力学发散")
    if rotations or oriented:
        # Quaternions q and -q denote the same pose. Interpolate in one hemisphere.
        quat = out[:, :, 5:9]
        dots = (quat[:-1] * quat[1:]).sum(-1)
        quat[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0), axis=0)[:, :, None]
    curves = [interp1d(t, out[:, j], axis=0)(times[k]) for j, k in enumerate(which)]
    if rotations or oriented:
        for curve in curves:
            curve[:, 5:9] /= np.linalg.norm(curve[:, 5:9], axis=1, keepdims=True)
    return curves


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with np.load(folder / "job.npz") as data:
        ts, q, cloud = (
            [data[f"{prefix}{i}"] for i in range(int(data["n"]))]
            for prefix in ["t", "q", "cloud"]
        )
        curves = run(
            Path(str(data["mesh"])),
            float(data["mass"]),
            cloud,
            q,
            ts,
            data["configs"],
            data["which"],
            rotations=True,
            efforts=[data[f"budget{i}"] for i in range(len(data["which"]))]
            if "budget0" in data
            else None,
        )
    np.savez(folder / "result.npz", *curves)
