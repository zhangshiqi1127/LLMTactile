"""Offline Genesis diagnostic: replay all measured joints against a freely moving convex asset."""

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import trimesh
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from .assets import digest
from .motion import ARM_JOINTS, HAND_JOINTS, LAYOUT, lift_paths
from .records import apply_review, assignments, load, read, scan, write


def paths(p, replay, drive):
    catalog = scan(update=False)
    found = {}
    for recording, s in zip(
        assignments(*catalog, p["name"], p["split"]), p["episodes"], strict=True
    ):
        ep = load(*recording)
        if digest(ep.path) != s["sha256"]:
            raise ValueError("记录发生变化")
        if s.get("review"):
            apply_review(ep, s["review"], s["sha256"])
        ts = ep.t + ep.hand_lag_s if ep.hand_lag_s is not None else ep.t
        q = np.c_[
            interp1d(
                ep.t,
                ep.arm,
                axis=0,
                bounds_error=False,
                fill_value=(ep.arm[0], ep.arm[-1]),
            )(ts),
            ep.joints,
        ]
        if drive == "action":
            cols = recording[-1]["features"]["action"]["names"]
            cmd = np.array(
                pq.read_table(ep.path, columns=["action"])["action"].to_pylist()
            )[: len(q)]
            q[:, 6:] = cmd[:, [cols.index(f"hand_joint_{i}.pos") for i in range(12)]]
            if not np.isfinite(q).all():
                raise ValueError("无效的控制指令")
        for d in lift_paths(ep, s):
            found[(ep.dataset, ep.episode, d["a"])] = d, q, ts
    for c in replay["clips"]:
        d, q, ts = found[(*c["group"][:2], c["start"])]
        a = max(0, d["a"] - 12)
        last = d["a"] + c["stop"]
        yield {
            "start": d["a"] - a,
            "xy": d["xyz"][0, :2],
            "q": q[a:last],
            "t": ts[a:last] - ts[a],
            "clip": c,
        }


def simulate(mesh_path, mass, records, mus, shifts, drive, stable, patch, dt=0.003):
    import genesis as gs

    start = time.time()
    mesh = trimesh.load(mesh_path, force="mesh")
    gs.init(backend=gs.cpu, logging_level="error")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt),
        rigid_options=gs.options.RigidOptions(
            enable_self_collision=False,
            enable_joint_limit=drive == "action",
            enable_torsional_friction=patch > 0,
            enable_rolling_friction=patch > 0,
            batch_links_info=True,
            batch_dofs_info=True,
            noslip_iterations=3,
        ),
        show_viewer=False,
    )
    table = 0.2
    scene.add_entity(
        gs.morphs.Plane(pos=(0, 0, table)),
        material=gs.materials.Rigid(
            friction=0.5, friction_torsional=0.001, friction_rolling=0.001
        ),
    )
    robot = scene.add_entity(
        gs.morphs.URDF(
            file=str(LAYOUT.with_name("ur7e_xhand.urdf")),
            fixed=True,
            pos=(0, 0, 0.2),
            merge_fixed_links=True,
            links_to_keep=["right_hand_link", "tool0"],
        ),
        material=gs.materials.Rigid(
            friction=1.0,
            friction_torsional=patch * 0.001,
            friction_rolling=patch * 0.001,
        ),
    )
    obj = scene.add_entity(
        gs.morphs.Mesh(file=str(mesh_path), pos=(-0.4, -0.14, 0.245), convexify=True),
        material=gs.materials.Rigid(
            rho=mass / mesh.convex_hull.volume,
            friction=0.01,
            friction_torsional=0.0,
            friction_rolling=0.0,
        ),
    )
    idx = np.repeat(np.arange(len(records)), len(mus) * len(shifts))
    mu = np.tile(np.repeat(mus, len(shifts)), len(records))
    scene.build(n_envs=len(idx))
    ids = [robot.get_joint(n).dofs_idx_local[0] for n in ARM_JOINTS + HAND_JOINTS]
    # Genesis uses max(mu_a, mu_b). Keep object-table friction fixed while varying the hand.
    robot.set_friction_ratio(np.tile(mu[:, None], (1, robot.n_links)))
    obj.set_mass(np.full(len(idx), mass))
    origin = np.array(
        [[*r["xy"], table - mesh.bounds[0, 2] + 0.0004] for r in records]
    )[idx]
    origin[:, :2] += np.tile(shifts, (len(records) * len(mus), 1)) * 0.001
    if stable:
        poses, _ = mesh.convex_hull.compute_stable_poses(n_samples=1, sigma=0.0)
        pose = next((p for p in poses if p[2, 2] > 0.8), poses[0])
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
        obj.set_quat(np.tile(quat, (len(idx), 1)))
        origin[:, 2] = table + pose[2, 3] + 0.0002
        origin[:, :2] -= (pose[:3, :3] @ mesh.convex_hull.center_mass)[:2]
    obj.set_pos(origin)
    print("Ready", time.time() - start, obj.get_mass().numpy().ravel()[:3], flush=True)
    t = np.arange(0, max(r["t"][-1] for r in records) + dt, dt)
    traj = np.stack(
        [
            interp1d(
                r["t"],
                r["q"],
                axis=0,
                bounds_error=False,
                fill_value=(r["q"][0], r["q"][-1]),
            )(t)
            for r in records
        ],
        axis=1,
    )
    pos = np.empty((len(t), len(idx), 3))
    pos[0] = origin
    robot.set_dofs_armature(np.full((len(idx), 12), 0.003), ids[6:])
    robot.set_dofs_kp(np.full((len(idx), 12), 3.0), ids[6:])
    robot.set_dofs_kv(np.full((len(idx), 12), 0.08), ids[6:])
    robot.set_dofs_position(traj[0, idx], ids, zero_velocity=True)
    n = 18 if drive == "measured" else 6
    for k in range(len(t) - 1):
        robot.set_dofs_position(traj[k, idx, :n], ids[:n], zero_velocity=False)
        robot.set_dofs_velocity((traj[k + 1, idx, :n] - traj[k, idx, :n]) / dt, ids[:n])
        if n == 6:
            robot.control_dofs_position(traj[k, idx, 6:], ids[6:])
        scene.step()
        pos[k + 1] = obj.get_pos().numpy()
        if k % 1000 == 499:
            print(
                k,
                time.time() - start,
                np.max(abs(pos[k] - origin), axis=0).round(3),
                flush=True,
            )
    if not np.isfinite(pos).all():
        raise ValueError("非有限位姿")
    out = []
    for i, r in enumerate(records):
        ts = r["t"][r["start"] :]
        c = r["clip"]
        x = interp1d(t, pos[:, idx == i, :], axis=0)(ts)
        pred = (x - x[0]) * 1000
        obs = np.array(c["obs"][: c["stop"]], float)
        data = []
        for j in range(len(mus) * len(shifts)):
            mae = float(np.nanmean(abs(pred[:, j, 2] - obs))) if not c["skip"] else None
            data.append(
                {
                    "mu": float(mus[j // len(shifts)]),
                    "offset_mm": shifts[j % len(shifts)],
                    "delta_mm": pred[:, j, :].round(3).tolist(),
                    "start_mm": (x[0, j] * 1000).round(3).tolist(),
                    "mae_mm": mae,
                }
            )
        print(
            c["start"],
            [round(z["mae_mm"], 1) if z["mae_mm"] is not None else None for z in data],
        )
        out.append(
            {
                "group": c["group"],
                "start": c["start"],
                "part": c["part"],
                "trials": data,
            }
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mus", type=float, nargs="+")
    parser.add_argument("--drive", choices=["action", "measured"], default="measured")
    parser.add_argument("--patch-mm", type=float, default=0.0)
    parser.add_argument("--stable", action="store_true")
    args = parser.parse_args()
    root = args.folder.resolve()
    if args.out.exists():
        parser.error("输出文件已存在，换一个文件名")
    if not 0 <= args.patch_mm <= 20:
        parser.error("无效接触半径")
    p = read(root / "physics.json")
    r = read(root / "replay.json")
    clips = list(paths(p, r, args.drive))
    mus = args.mus or [p["estimated"]["friction"]]
    if not clips or not (root / "smoke.obj").is_file():
        parser.error("需要已完成原生检查且有双指片段的目录")
    if not all(0.01 <= mu <= 5 for mu in mus):
        parser.error("无效的摩擦系数")
    rows = simulate(
        root / "smoke.obj",
        p["measured_mass_kg"],
        clips,
        mus,
        [[0, 0], [3, 0], [-3, 0], [0, 3], [0, -3]],
        args.drive,
        args.stable,
        args.patch_mm,
    )
    write(
        args.out,
        {
            "name": p["name"],
            "drive": args.drive,
            "patch_mm": args.patch_mm,
            "stable": args.stable,
            "dt_s": 0.003,
            "mass_kg": p["measured_mass_kg"],
            "source": root.name,
            "hashes": {
                file.name: digest(file)
                for file in [
                    root / "smoke.obj",
                    root / "physics.json",
                    root / "replay.json",
                    LAYOUT.with_name("ur7e_xhand.urdf"),
                    Path(__file__),
                ]
            },
            "clips": rows,
        },
    )
