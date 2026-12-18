#!/usr/bin/env python3
"""Compare fixed-source and imported convex colliders at sampled points."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'ur7e_xhand_sim')]
from platform_asset import TABLE_TOP_Z
from risk_mvp.scene import OBJECT_XY

out=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1'
results={}
for ident,folder in [('new_12','container_audit'),('new_12_raw','container_audit_raw'),('new_22','case_audit'),('new_22_detail','case_audit_detail'),('new_22_fine','case_audit_fine'),('new_22_raw','case_audit_raw')]:
    if not (out/folder/'collision_audit.json').exists(): continue
    obj=ident.removesuffix('_detail').removesuffix('_fine').removesuffix('_raw')
    meta=json.loads((ROOT/f'risk_mvp/assets/expansion_48/preflight_v1/meshes/{obj}/usd_collision_parts/metadata.json').read_text())
    sources=[trimesh.load(ROOT/p['path'],force='mesh',process=True) for p in meta['parts']]
    hull=trimesh.load(out/f'assemblies/{obj}/assembly_hull.obj',force='mesh')
    lo,hi=hull.bounds;mid=(lo+hi)/2
    rng=np.random.default_rng(48)
    points=rng.uniform(lo,hi,size=(2000,3))
    expected=np.stack([m.contains(points) for m in sources]).any(axis=0)
    world=points-mid+np.array([*OBJECT_XY,TABLE_TOP_Z+(hi[2]-lo[2])/2+.001])
    imported=np.zeros(len(points),dtype=bool)
    files=sorted((out/folder).glob('collision_part_*.obj'))
    if not files:raise ValueError(f'no collision meshes: {folder}')
    for path in files:
        m=trimesh.load(path,force='mesh',process=True)
        if not m.is_watertight: raise ValueError(f'non-watertight collision mesh: {path}')
        imported |= m.contains(world)
    tp=int((expected&imported).sum());fp=int((~expected&imported).sum())
    fn=int((expected&~imported).sum());tn=int((~expected&~imported).sum())
    normalized=(points-lo)/(hi-lo)
    near_bbox=np.any((normalized<.1)|(normalized>.9),axis=1)
    near_empty=near_bbox & ~expected
    results[ident]={'samples_uniform_inside_bbox':len(points),'seed':48,'collider_parts':len(files),
        'source_occupied':int(expected.sum()),'tp':tp,'fp':fp,'fn':fn,'tn':tn,
        'false_occupied_fraction_of_source_empty':fp/max(fp+tn,1),
        'bbox_edge_region_source_empty_samples':int(near_empty.sum()),
        'bbox_edge_region_false_occupied_fraction':float((near_empty&imported).sum()/max(near_empty.sum(),1)),
        'missed_fraction_of_source_occupied':fn/max(tp+fn,1),
        'limitations':'points only; noisy for thin shells, no contact force or wall-thickness test'}
    print(ident,results[ident],flush=True)
(out/'compound_point_fidelity.json').write_text(json.dumps(results,indent=2)+'\n')
