#!/usr/bin/env python3
"""Check four interior axis points in the decomposed tube collider."""
import json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
mesh=trimesh.load(ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes/new_10/nonconvex_surface_candidate.obj',force='mesh')
lo,hi=mesh.bounds
fractions=np.array([.2,.5,.8,.95]);points=np.c_[np.zeros(4),np.zeros(4),.01+(hi[2]-lo[2])*fractions]
folder=OUT/'nonconvex_new_10_forced'
parts=[trimesh.load(p,force='mesh',process=True) for p in sorted(folder.glob('collision_part_*.obj'))]
if not parts:raise RuntimeError('no collision parts')
inside=np.stack([m.contains(points) for m in parts]).any(axis=0)
data={'object':'new_10','axis_height_fraction':fractions.tolist(),
      'collision_parts':len(parts),'axis_points_inside_any_collider':inside.tolist(),
      'note':'four center-axis point tests at initial pose only; no guarantee of wall fidelity, contact or deformation'}
(OUT/'tube_cavity_probe.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data))
