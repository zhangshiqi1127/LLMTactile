#!/usr/bin/env python3
"""Prepare a smooth, flat-base proxy for a spherical stress ball, separately."""
import json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/stress_ball_smooth'
if out.exists() and any(out.iterdir()): raise FileExistsError(out)
out.mkdir(parents=True,exist_ok=True)
original=trimesh.load(ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes/new_32/fem_candidate_surface.obj',force='mesh')
mesh=trimesh.creation.icosphere(subdivisions=3,radius=1.)
mesh.vertices[:,2]=np.maximum(mesh.vertices[:,2],-.92)
mesh.apply_scale(original.extents/mesh.extents)
mesh.apply_translation(original.bounds.mean(0)-mesh.bounds.mean(0))
if not mesh.is_watertight or mesh.volume<=0 or np.min(mesh.area_faces)<=1e-15:
    raise ValueError('invalid surface')
mesh.export(out/'stress_ball.obj')
data={'description':'smooth sphere with flattened base; independent simplified FEM geometry',
      'bbox_mm':(mesh.extents*1000).tolist(),'faces':len(mesh.faces),
      'original_volume_cm3':float(original.volume*1e6),'proxy_volume_cm3':float(mesh.volume*1e6),
      'warning':'not original scan; fixed mass implies a different effective density'}
(out/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data))
