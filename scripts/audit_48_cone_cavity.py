#!/usr/bin/env python3
"""Check four interior axis points in the exported cone colliders."""
import json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
mesh=trimesh.load(ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes/new_15/nonconvex_surface_candidate.obj',force='mesh')
lo,hi=mesh.bounds
zs=lo[2]+(hi[2]-lo[2])*np.array([.2,.5,.8,.95])
points=np.c_[np.zeros(4),np.zeros(4),zs+.01-lo[2]]
results=[]
for folder in ('nonconvex_new_15','nonconvex_new_15_forced'):
    parts=[trimesh.load(p,force='mesh',process=True) for p in sorted((OUT/folder).glob('collision_part_*.obj'))]
    if not parts:raise RuntimeError(f'no collider parts in {folder}')
    contains=np.stack([m.contains(points) for m in parts]).any(axis=0)
    results.append({'source':folder,'collision_parts':len(parts),'axis_points_inside_any_collider':contains.tolist()})
data={'object':'new_15','axis_height_fraction':[.2,.5,.8,.95],
      'note':'four center-axis point tests at initial pose only; no guarantee of cavity walls, contact or thin-shell deformation',
      'results':results}
(OUT/'cone_cavity_probe.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data))
