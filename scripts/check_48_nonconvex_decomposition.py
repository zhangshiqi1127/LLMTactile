#!/usr/bin/env python3
"""Inspect Genesis convex decomposition of one existing nonconvex surface.

This is a dynamic build/settle diagnostic, not XHand contact validation or a
claim that cavities and thin walls are faithfully reproduced.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
import genesis as gs

ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument('--id',required=True)
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--error-threshold',type=float,default=.02,
                help='Genesis decomposition threshold; 0 requests decomposition unconditionally')
args=ap.parse_args()
mesh_path=ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes'/args.id/'nonconvex_surface_candidate.obj'
if not mesh_path.exists():raise FileNotFoundError(mesh_path)
if args.out.exists() and any(args.out.iterdir()):raise FileExistsError(args.out)
args.out.mkdir(parents=True,exist_ok=True)
m=trimesh.load(mesh_path,force='mesh',process=True)
if m.is_empty or not np.isfinite(m.vertices).all():raise ValueError('invalid mesh')
gs.init(backend=gs.cpu,precision='64',logging_level='warning')
s=gs.Scene(sim_options=gs.options.SimOptions(dt=1/300),show_viewer=False)
s.add_entity(gs.morphs.Plane())
# Set low threshold to request more faithful decomposition of a cavity.
obj=s.add_entity(gs.morphs.Mesh(file=str(mesh_path),pos=(0,0,.01-m.bounds[0,2]),
                               convexify=True,decompose_object_error_threshold=args.error_threshold),
                 material=gs.materials.Rigid(rho=600,friction=.8))
s.build()
geoms=obj.base_link.geoms
parts=[]
for i,g in enumerate(geoms):
    vertices=g.get_verts().detach().cpu().numpy().reshape(-1,3)
    faces=np.asarray(g.mesh.trimesh.faces)
    trimesh.Trimesh(vertices=vertices,faces=faces,process=False).export(args.out/f'collision_part_{i:03d}.obj')
    parts.append({'index':i,'convex':bool(g.is_convex),'vertices':len(vertices),'faces':len(faces)})
for _ in range(60):s.step()
pos=obj.get_pos().detach().cpu().numpy().reshape(-1)
record={'id':args.id,'source':str(mesh_path.relative_to(ROOT)),
        'input_watertight':bool(m.is_watertight),'input_bbox_mm':(m.extents*1000).tolist(),
        'requested_decomposition_error':args.error_threshold,'n_collision_geoms':len(geoms),'geoms':parts,
        'position_after_60_steps_m':pos.tolist(),'position_finite':bool(np.isfinite(pos).all()),
        'limitations':['isolated shape and drop only','does not measure cavity contact fidelity',
                       'rigid model cannot deform or fracture']}
(args.out/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
print(json.dumps(record),flush=True)
