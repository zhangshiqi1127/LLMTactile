#!/usr/bin/env python3
"""Prepare a smoother reduced-complexity natural sponge FEM proxy."""
import json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/sponge_smooth'
if out.exists() and any(out.iterdir()): raise FileExistsError(out)
out.mkdir(parents=True,exist_ok=True)
original=trimesh.load(ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes/new_26/fem_candidate_surface.obj',force='mesh')
mesh=original.simplify_quadric_decimation(face_count=2500)
trimesh.smoothing.filter_taubin(mesh,lamb=.5,nu=.53,iterations=5)
mesh.apply_scale(original.extents/mesh.extents)
mesh.apply_translation(original.bounds.mean(axis=0)-mesh.bounds.mean(axis=0))
if not mesh.is_watertight or mesh.volume <= 0 or np.min(mesh.area_faces)<=1e-15:
    raise ValueError('invalid surface')
mesh.export(out/'sponge.obj')
data={'description':'simplified, smoothed mesh; independent FEM proxy',
      'bbox_mm':(mesh.extents*1000).tolist(),'faces':len(mesh.faces),
      'original_volume_cm3':float(original.volume*1e6),'proxy_volume_cm3':float(mesh.volume*1e6),
      'warning':'geometry approximated; fixed mass implies a different effective density'}
(out/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data))
