#!/usr/bin/env python3
"""Run isolated soft grasp on resized source pillow tetrahedra, not a catalog edit."""
import json
import runpy
import sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import genesis.utils.element as elements
import verify_48_soft_contact_pilot
from risk_mvp import soft_grasp

args=sys.argv[1:];out=Path(args[args.index('--out')+1])
backup=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1/pillow_backup'
source=np.load(backup/'pillow_source_tets_scaled.npz')
src_v,src_t=source['vertices_m'],source['tetrahedra']
orig_loader=soft_grasp.object_mesh
orig_elements=elements.mesh_to_elements
calls=[]

def loader(a):
    if a.shape!='dataset48:pillow_backup':return orig_loader(a)
    m=trimesh.load(backup/'pillow_surface.obj',force='mesh',process=True)
    if not m.is_watertight or m.volume<=0:raise ValueError('invalid pillow surface')
    lo,hi=m.bounds;m.apply_translation(-(lo+hi)/2)
    return m,float(m.extents[2]/2)

def source_elements(surface_trimesh,tet_cfg):
    surface=np.asarray(surface_trimesh.vertices)
    dist,idx=cKDTree(src_v).query(surface)
    if len(set(idx))!=len(surface) or dist.max()>1e-6:
        raise ValueError('surface/source tetra vertex mapping mismatch')
    interior=np.setdiff1d(np.arange(len(src_v)),idx)
    old_to_new=np.empty(len(src_v),int)
    old_to_new[idx]=np.arange(len(idx));old_to_new[interior]=np.arange(len(idx),len(src_v))
    calls.append({'surface_vertices':len(surface),'max_mapping_error_m':float(dist.max())})
    return np.concatenate([surface,src_v[interior]]),old_to_new[src_t]

soft_grasp.object_mesh=loader
elements.mesh_to_elements=source_elements
try:
    runpy.run_module('scripts.diagnose_48_soft_visual',run_name='__main__')
    if len(calls)!=1:raise RuntimeError(f'expected one source tetra mesh; calls={len(calls)}')
finally:
    elements.mesh_to_elements=orig_elements
    out.mkdir(parents=True,exist_ok=True)
    (out/'source_tet_adapter.json').write_text(json.dumps({'calls':calls,'source_tets':len(src_t),
        'note':'process-local source tetra adaptation; Genesis still splits all-surface tetrahedra'},indent=2)+'\n')
