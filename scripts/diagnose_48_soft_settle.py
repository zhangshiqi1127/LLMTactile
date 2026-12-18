#!/usr/bin/env python3
"""No-grasp one-second FEM settling and volume audit, sampled at 60 Hz."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
import genesis as gs
import verify_48_soft_contact_pilot  # process-local loader
from risk_mvp import soft_grasp

original = gs.morphs.Mesh.__init__
def mesh_init(self, *a, **kw):
    if 'dataset48:new_30_smooth32_' in str(kw.get('file', '')):
        kw.update(nobisect=False, mindihedral=20)
    return original(self, *a, **kw)
gs.morphs.Mesh.__init__ = mesh_init

def det6(v, t):
    tet = v[t]
    d = tet[:, 1:] - tet[:, :1]
    return np.einsum('ij,ij->i', np.cross(d[:, 0], d[:, 1]), d[:, 2])

def run(a, E, offsets):
    if len(offsets) != 1:
        raise ValueError('one environment required')
    sc = soft_grasp.SoftScene(a, E, offsets)
    sc.robot.set_dofs_position(sc.home, sc.idx, zero_velocity=True)
    sc.robot.control_dofs_position(sc.home, sc.idx)
    ref, tet = sc.rest, sc.el
    initial_det = det6(ref, tet)
    if np.any(abs(initial_det) < 1e-21):
        raise ValueError('degenerate reference tetrahedron')
    weights = abs(initial_det)
    def center(v):
        return np.average(v[tet].mean(axis=1), axis=0, weights=weights)
    p0 = center(ref)
    samples = []
    steps = round(1 / a.dt)
    for step in range(steps + 1):
        if step % 5 == 0:
            verts = sc.verts()[0]
            ratio = det6(verts, tet) / initial_det
            contacts = int(sc.scene.sim.coupler.rigid_fem_contact.n_contact_pairs[None])
            samples.append({'step': step, 'center_m': center(verts).tolist(),
                            'min_z_m': float(verts[:,2].min()),
                            'min_volume_ratio': float(ratio.min()),
                            'inverted': int(np.count_nonzero(ratio < 0)),
                            'near_collapse': int(np.count_nonzero(ratio < .1)),
                            'robot_contacts': contacts,
                            'finite': bool(np.isfinite(verts).all())})
        if step < steps:
            sc.scene.step()
    result = {'shape': a.shape, 'E_Pa': E, 'mass_kg': sc.mass_kg, 'dt_s': a.dt,
              'duration_s': steps*a.dt, 'floor_z_m': sc.floor,
              'center_displacement_mm': ((np.asarray(samples[-1]['center_m'])-p0)*1000).tolist(),
              'min_volume_ratio': min(s['min_volume_ratio'] for s in samples),
              'max_inverted_elements': max(s['inverted'] for s in samples),
              'max_robot_contacts': max(s['robot_contacts'] for s in samples),
              'finite': all(s['finite'] for s in samples), 'samples': samples,
              'limitations': 'Volume and contact sampled every five physics steps; gravity and floor are active; no press or grasp; no claim of real material accuracy.'}
    (a.out/'settle.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'samples'}), flush=True)
    return {}, {'E': E, 'settle_output': 'settle.json'}

soft_grasp.run = run
soft_grasp.plot = lambda *args: None
soft_grasp.main()
