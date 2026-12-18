"""Select a common stable integration step on the training baseline only."""

import subprocess
import tempfile
import sys
from pathlib import Path
import numpy as np
from .records import ROOT
from .behavior_search import SHIFTS, profile
from .contact import native_curves


def choose_step(train, prior):
    if not train or any(c.meta["part"] != "fit" for c, _, _ in train):
        raise ValueError("步长选择只能使用拟合组")
    data = [(c.meta["group"], cmd, obs) for c, cmd, obs in train]
    for dt in (0.001, 0.0005, 0.00025, 0.000125):
        for _, cmd, _ in train:
            cmd.cfg[5] = dt
        try:
            for s in SHIFTS:
                profile(data, prior, s)
        except ArithmeticError:
            continue
        return dt
    raise ArithmeticError("基准在四档积分步长均未稳定")


def curves(mesh, mass, clips, trials):
    steps = {r["config"][5] for r in trials}
    if len(steps) != 1:
        raise ValueError("同物体必须使用同一个积分步长")
    dt = steps.pop()
    if dt == 0.001:
        return native_curves(mesh, mass, clips, trials)
    args = dict(
        mesh=str(mesh),
        mass=mass,
        dt=dt,
        n=len(clips),
        cfg=[r["config"] for r in trials],
        which=[r["clip"] for r in trials],
    )
    for i, c in enumerate(clips):
        args.update(
            {
                f"t{i}": c.time,
                f"hand{i}": c.angles["governed"],
                f"pos{i}": c.paths["governed"],
            }
        )
    for i, r in enumerate(trials):
        args[f"effort{i}"] = r["effort_N"]
    with tempfile.TemporaryDirectory() as temp:
        np.savez(Path(temp) / "job.npz", **args)
        subprocess.run(
            [sys.executable, "-u", "-m", "scripts.phone_physics.behavior_step", temp],
            cwd=ROOT,
            check=True,
        )
        with np.load(Path(temp) / "curves.npz") as data:
            return [data[f"arr_{i}"] for i in range(len(trials))]


if __name__ == "__main__":
    from .contact_native import run

    temp = Path(sys.argv[1])
    with np.load(temp / "job.npz") as a:
        n = int(a["n"])
        y = run(
            Path(str(a["mesh"])),
            float(a["mass"]),
            [a[f"pos{i}"] for i in range(n)],
            [a[f"hand{i}"] for i in range(n)],
            [a[f"t{i}"] for i in range(n)],
            a["cfg"],
            a["which"],
            dt=float(a["dt"]),
            rotations=True,
            efforts=[a[f"effort{i}"] for i in range(len(a["which"]))],
        )
        np.savez(temp / "curves.npz", *y)
