"""CPU Genesis vertical pinch rig in SI units. No graphics or hardware."""

import tempfile
from pathlib import Path

import numpy as np


def link(name, mass, size=None):
    shape = f'<geometry><box size="{size}"/></geometry>'
    shape = f"<visual>{shape}</visual><collision>{shape}</collision>" if size else ""
    return f'<link name="{name}"><inertial><mass value="{mass}"/><inertia ixx=".0001" ixy="0" ixz="0" iyy=".0001" iyz="0" izz=".0001"/></inertial>{shape}</link>'


def joint(parent, child, xyz, axis, low=-0.4):
    return f'<joint name="{child}_slide" type="prismatic"><parent link="{parent}"/><child link="{child}"/><origin xyz="{xyz}"/><axis xyz="{axis}"/><limit lower="{low}" upper=".4" effort="1000" velocity="10"/><dynamics damping="0" friction="0"/></joint>'


def files(out):
    def dump(name, body):
        p = out / f"{name}.urdf"
        p.write_text(f'<robot name="{name}"><link name="base"/>{body}</robot>')
        return str(p)

    block = link("load", 0.1, ".06 .055 .10") + joint(
        "base", "load", "0 0 .1", "0 0 1", 0
    )
    hand = link("carriage", 20) + joint("base", "carriage", "0 0 .1", "0 0 1")
    for s, n in [(1, "right"), (-1, "left")]:
        hand += link(n, 0.25, ".02 .045 .25") + joint(
            "carriage", n, f"{s * 0.04005} 0 0", f"{-s} 0 0"
        )
    return dump("load", block), dump("pads", hand)


def setup(out, masses, mus, dt):
    import genesis as gs

    gs.init(backend=gs.cpu, logging_level="error")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt),
        rigid_options=gs.options.RigidOptions(
            enable_joint_limit=True,
            batch_links_info=True,
            batch_dofs_info=True,
            noslip_iterations=6,
            constraint_timeconst=0.004,
            noslip_tolerance=1e-6,
        ),
        show_viewer=False,
    )
    obj, hand = [
        scene.add_entity(
            gs.morphs.URDF(file=f, fixed=True),
            material=gs.materials.Rigid(friction=1.0),
        )
        for f in files(out)
    ]
    scene.build(n_envs=len(mus))
    for b in [obj, hand]:
        b.set_friction_ratio(np.tile(mus[:, None], (1, b.n_links)))
    obj.set_mass(masses)
    return scene, obj, hand


def rollout(clips, dt=0.002):
    """Drive balanced pads by the normal proxy. Never prescribe the load motion."""
    masses = np.concatenate([np.full(len(c["mus"]), c["mass"]) for c in clips])
    mus = np.concatenate([c["mus"] for c in clips])
    with tempfile.TemporaryDirectory() as tmp:
        scene, obj, hand = setup(Path(tmp), masses, mus, dt)
    t = np.arange(0, max(c["t"][-1] for c in clips) + dt, dt)
    z = np.array([np.interp(t, c["t"], c["z"]) for c in clips]) * 0.001
    normal = np.array([np.interp(t[:-1] + 0.5 * dt, c["t"], c["N"]) for c in clips])
    source = np.repeat(np.arange(len(clips)), [len(c["mus"]) for c in clips])
    q = np.zeros((len(mus), len(t)))
    forces = np.full((len(mus), 3), 20.50 * 9.81)
    pad = np.zeros(len(mus))
    for k in range(len(t) - 1):
        v = (z[source, k + 1] - pad) / dt
        hand.set_dofs_velocity(v[:, None], [0])
        forces[:, 1:] = normal[source, k, None] * 0.5
        hand.control_dofs_force(forces)
        scene.step()
        q[:, k + 1] = obj.get_dofs_position().numpy().ravel() * 1000
        pad = hand.get_dofs_position().numpy()[:, 0].copy()
    if not np.isfinite(q).all():
        raise ValueError("Genesis 回放发散")
    return [
        np.array([np.interp(c["t"], t, y) for y in q[source == i]])
        for i, c in enumerate(clips)
    ]


if __name__ == "__main__":
    import sys

    from .records import read, write

    path = Path(sys.argv[1])
    clips = read(path)
    # Positive/negative controls share the very same solver and batch as real clips.
    t = np.arange(0, 3.05, 0.05)
    z = np.clip(t - 0.3, 0, 1) * 50
    controls = [
        {"t": t, "z": z, "N": t * 0 + 2, "mass": m, "mus": [0.4, 0.6, 1.2]}
        for m in [0.1, 0.2]
    ]
    results = rollout([*clips, *controls])
    final = np.array([q[:, -1] for q in results[-2:]])
    expected = np.array([[0.0, 50, 50], [0, 0, 50]])
    if np.max(abs(final - expected)) > 5:
        raise ValueError(f"夹持对照失败 {final}")
    print("夹持对照末端高度 mm", final.round(2).tolist(), flush=True)
    write(path, [q.round(5).tolist() for q in results[:-2]])
