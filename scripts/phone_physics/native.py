"""Headless Genesis import and gravity step for an isolated material. No robot connection."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from .assets import digest
from .elastic import proxy, thin
from .records import ROOT, read, write


def check_gravity(dt, rigid_dz, displacements=None, weights=None):
    """Three semi-implicit Euler steps without contacts. Verify magnitude, drift and shape."""
    expected = -9.81 * dt**2 * 6
    err = abs(rigid_dz / expected - 1)
    if not np.isfinite(err) or err > 0.05:
        raise ValueError(f"刚体重力位移相对偏差 {err:.1%}")
    status = {
        "rigid_dz_m": rigid_dz,
        "expected_dz_m": expected,
        "rigid_relative_error": float(err),
        "dt_s": dt,
    }
    if displacements is not None:
        dz = float(np.average(displacements[:, 2], weights=weights))
        errors = displacements - [0.0, 0.0, expected]
        rms = float(np.sqrt(np.mean(np.sum(errors**2, axis=1))) / abs(expected))
        err = abs(dz / expected - 1)
        if not np.isfinite(err + rms) or err > 0.05 or rms > 0.15:
            raise ValueError(
                f"FEM 重力位移相对偏差 {err:.1%}，全节点相对 RMS {rms:.1%}"
            )
        status.update(fem_dz_m=dz, fem_relative_error=err, fem_vertex_relative_rms=rms)
    return status


def smoke(folder):
    import genesis as gs

    config = read(folder / "physics.json")
    if not config["genesis"]:
        raise ValueError("需先完成称重与材料标注")
    g = config["geometry"]
    src = ROOT / g["file"]
    if digest(src) != g["sha256"]:
        raise ValueError("网格内容已改变")
    mesh = trimesh.load(src, process=False)
    params = config["genesis"]
    shell = thin(mesh)
    mesh, scale = proxy(mesh, "fem_material" in params)
    filename = folder / "smoke.obj"
    mesh.export(filename, digits=11)
    gs.init(backend=gs.cpu, logging_level="warning")
    dt = params.get("sim_options", {}).get("dt", 0.001)
    height = max(0.05, float(0.02 - mesh.bounds[0, 2])) if shell else 0.5
    kwargs = {}
    if "fem_material" in params:
        kwargs["fem_options"] = gs.options.FEMOptions(**params["fem_options"])
    scene = gs.Scene(
        show_viewer=False, sim_options=gs.options.SimOptions(dt=dt), **kwargs
    )
    rigid = scene.add_entity(
        gs.morphs.Mesh(
            file=str(filename),
            pos=(-max(0.5, 2 * float(mesh.extents[0])), 0.0, height),
            convexify=True,
        ),
        material=gs.materials.Rigid(**params["rigid_material"]),
    )
    if "fem_material" in params:
        fem = scene.add_entity(
            gs.morphs.Mesh(
                file=str(filename),
                pos=(0.0, 0.0, height),
                **params.get("fem_mesh_options", {"quality": not shell}),
                maxvolume=-1.0 if shell else float(mesh.volume / 500),
                minratio=1.3,
                mindihedral=7,
            ),
            material=gs.materials.FEM.Elastic(**params["fem_material"]),
        )
    else:
        fem = None
    scene.build()
    rigid.set_mass(params["mass_kg"])

    def arr(t):
        return t.detach().cpu().numpy()

    m = float(arr(rigid.get_mass()).reshape(-1)[0])
    np.testing.assert_allclose(m, params["mass_kg"], rtol=2e-5)
    result = {
        "rigid_mass_kg": m,
        "thin_shell": shell,
        "proxy_triangles": len(mesh.faces),
        "volume_correction_scale": float(scale),
        "proxy_volume_m3": float(mesh.volume),
    }
    if fem is not None:
        v = arr(fem.get_state().pos).reshape(-1, 3)
        tet = arr(fem.get_el2v()).reshape(-1, 4).astype(int)
        t = v[tet]
        volumes = np.abs(np.linalg.det(t[:, 1:].astype(float) - t[:, :1])) / 6
        volume = volumes.sum()
        weights = np.bincount(
            tet.ravel(), weights=np.repeat(volumes / 4, 4), minlength=len(v)
        )
        result.update(
            tetrahedra=len(tet),
            tet_volume_m3=float(volume),
            fem_mass_from_tets_kg=float(volume * params["fem_material"]["rho"]),
        )
        np.testing.assert_allclose(result["fem_mass_from_tets_kg"], m, rtol=0.001)
    z = float(arr(rigid.get_pos()).reshape(-1, 3)[0, 2])
    for _ in range(3):
        scene.step()
    dz = float(arr(rigid.get_pos()).reshape(-1, 3)[0, 2]) - z
    if fem is not None:
        moved = arr(fem.get_state().pos).reshape(-1, 3)
        result.update(check_gravity(dt, dz, moved - v, weights))
    else:
        result.update(check_gravity(dt, dz))
    # Model check only. Replay the estimated vertical support, not the full robot grasp.
    checks = [
        event["load_N"]
        for s in config["episodes"]
        for event in s["events"]
        if event["partition"] == "check"
    ]
    result["check_load_N"] = checks
    result["vertical_replay_m_s2"] = {}

    def velocity():
        return float(arr(rigid.get_vel()).reshape(-1, 3)[0, 2])

    values = []
    for load in checks:
        before = velocity()
        rigid.links[0].apply_external_force(
            np.array([0.0, 0.0, load]), ref=gs.link_ref_frame.link_COM
        )
        scene.step()
        acc = (velocity() - before) / dt
        np.testing.assert_allclose(acc, load / m - 9.81, atol=0.03, rtol=0.005)
        values.append(acc)
    result["vertical_replay_m_s2"]["measured_mass"] = values
    write(folder / "native_check.json", result)
    page = folder / "index.html"
    if page.is_file():
        page.write_text(
            page.read_text().replace(
                "<!--native-->", '<a href="native_check.json">仿真回读</a>'
            )
        )
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    smoke(p.parse_args().folder.resolve())
