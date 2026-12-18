"""Load metric phone meshes and map fitted / declared parameters into simulator units."""

import hashlib
import math
import re
from pathlib import Path

import numpy as np
import trimesh

from .elastic import thin
from .records import INBOX, ROOT, read


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def geometry(name, asset=None):
    if asset:
        directory = Path(asset).resolve()
        if directory.name != "asset":
            directory = directory / "asset"
    else:
        pattern = re.compile(re.escape(name) + r"_v(\d+)$")
        matches = [
            (int(match.group(1)), path / "asset")
            for path in (ROOT / "outputs/phone_mesh").iterdir()
            if (match := pattern.fullmatch(path.name))
            and (path / "asset/info.json").is_file()
            and (path / "quality.json").is_file()
        ]
        if not matches:
            raise ValueError(f"请先运行 ./reconstruct {name} 或指定 --mesh 输出目录")
        directory = max(matches)[1]
    info = read(directory / "info.json")
    files = list(directory.glob("*_surface.ply"))
    if (
        len(files) != 1
        or info["unit"] != "m"
        or info.get("scale_from") == "unscaled"
        or str(info.get("scale_source", "")).startswith("placeholder")
    ):
        raise ValueError("需要已定标的米制封闭 PLY")
    path = files[0]
    m = trimesh.load(path, process=False)
    if (
        not m.is_volume
        or not np.isfinite(m.volume)
        or not np.allclose(m.extents * 1000, info["xyz_mm"], atol=0.01)
    ):
        raise ValueError("体积无效或网格与 info.json 尺寸不一致")
    record = {
        "file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "sha256": digest(path),
        "volume_m3": float(m.volume),
        "thin_shell": thin(m),
        "sphericity": float((36 * np.pi * m.volume**2) ** (1 / 3) / m.area),
        "dimensions_mm": info["xyz_mm"],
        "scale_from": info.get("scale_from"),
        "com_uniform_m": m.center_mass.tolist(),
        "inertia_per_kg_m2": (m.moment_inertia / m.volume).tolist(),
    }
    return record, m


def positive(x, key):
    if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
        raise ValueError(f"{key} 应为正数")
    return float(x)


def initial(name, geom):
    path = INBOX / name / "object.json"
    obj = read(path) if path.exists() else {}
    body = obj.get("body_type")
    if body not in (None, "rigid", "soft"):
        raise ValueError("object.json 的 body_type 请填 rigid、soft 或 null")
    measured = obj.get("mass_g")
    if measured is not None:
        measured = positive(measured, "mass_g") * 0.001
    path = INBOX / name / "physics_prior.json"
    if not path.exists():
        path = ROOT / "configs/phone_physics/priors" / f"{name}.json"
    raw = read(path) if path.exists() else {}
    # Only allow material priors. Legacy mass and model guesses have no effect.
    p = {
        "source": raw.get("source", "user_prior") if raw else "generic_placeholder",
        "description": raw.get("description", ""),
        "sha256": digest(path) if path.exists() else None,
        "model": {"rigid": "rigid", "soft": "fem", None: None}[body],
        "friction": positive(raw.get("friction", 0.6), "friction"),
        "defaults": [] if "friction" in raw else ["friction"],
    }
    if not 0.01 <= p["friction"] <= 5:
        raise ValueError("摩擦系数不在当前仿真范围内")
    if body == "soft":
        dims = geom["dimensions_mm"]
        p["rounded"] = raw.get(
            "rounded", geom["sphericity"] >= 0.90 and max(dims) / min(dims) < 1.6
        )
        if type(p["rounded"]) is not bool:
            raise ValueError("rounded 需要 true 或 false")
        p.update(E_Pa=raw.get("E_Pa"), nu=raw.get("nu", 0.4))
        if "nu" not in raw:
            p["defaults"].append("nu")
        if p["E_Pa"] is not None and not 1e3 < positive(p["E_Pa"], "E_Pa") < 1e10:
            raise ValueError("E_Pa 超出拟合范围")
        if type(p["nu"]) not in (float, int) or not 0 <= p["nu"] < 0.5:
            raise ValueError("需要 0 ≤ nu < 0.5")
    return p, measured


def simulator(values, volume, shell=False):
    """Rigid pair follows risk_mvp/scene.py. Soft pair follows SAP in soft_grasp.py."""
    mass = values["mass_kg"]
    rho = mass / volume
    mu = values["friction"]
    settings = {
        "model": values["model"],
        "mass_kg": mass,
        "density_kg_m3": rho,
        "environment_kwargs": {
            "cube_mass_kg": mass,
            "cube_friction": mu,
            "robot_friction": mu,
        },
        "rigid_material": {"rho": rho, "friction": mu},
        "rigid_hand_friction": mu,
    }
    if values["model"] == "fem":
        hand = 0.8
        settings.update(
            fem_material={
                "E": values["E_Pa"],
                "nu": values["nu"],
                "rho": rho,
                "model": "linear_corotated",
                "friction_mu": mu**2 / hand,
            },
            hand_coup_friction=hand,
            fem_options={
                "use_implicit_solver": True,
                "damping_alpha": 0.0,
                "damping_beta": 0.01,
            },
        )
        if shell:
            # Very light shells can hit the default absolute PCG stopping
            # threshold before appreciable motion. Keep the measured mass and E.
            settings["fem_options"].update(
                pcg_threshold=1e-11, n_pcg_iterations=1200, damping_beta=0.0
            )
            settings["sim_options"] = {"dt": 0.0001}
            settings["fem_mesh_options"] = {"quality": False, "nobisect": False}
    return settings
