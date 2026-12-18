#!/usr/bin/env python3
"""Rebuild sampled FEM tets and report rest-element quality, not simulation damage."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT), str(ROOT/'ur7e_xhand_sim')]
import genesis as gs
from genesis.utils import mesh as mu
from genesis.utils.element import split_all_surface_tets
from platform_asset import TABLE_TOP_Z
from risk_mvp.scene import OBJECT_XY

gs.init(backend=gs.cpu, precision='64', logging_level='warning')
root=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
cases=[('jelly_smooth32_60hz','new_30_smooth32'),('soft_expand_new_26','new_26'),('soft_expand_new_32','new_32')]
out={}
for folder, ident in cases:
    source=root/folder
    audit=json.loads((source/'tet_volume_ratio_audit.json').read_text())
    candidates=list(source.glob('dataset48:*_flat3.0.obj'))
    if len(candidates)!=1: raise ValueError(f'{folder}: surface candidates {candidates}')
    m=trimesh.load(candidates[0],force='mesh',process=False)
    config=dict(order=1,mindihedral=10,minratio=1.1,nobisect=True,quality=True,maxvolume=2e-7,verbose=0)
    v,e=mu.tetrahedralize_mesh(m,config)
    orig_count=len(e)
    v=v+np.array([*OBJECT_XY,TABLE_TOP_Z+m.extents[2]/2+.0003])
    v,e=split_all_surface_tets(v,e)
    t=v[e]; a=t[:,1:]-t[:,:1]
    vol6=np.abs(np.einsum('ij,ij->i',np.cross(a[:,0],a[:,1]),a[:,2]))
    edges=np.stack([np.linalg.norm(t[:,i]-t[:,j],axis=1) for i in range(4) for j in range(i+1,4)],axis=1)
    # Dimensionless mean-ratio quality: 1 for a regular tet, 0 for a collapsed one.
    quality=12*(vol6/2)**(2/3)/np.sum(edges**2,axis=1)
    ids=sorted({i for r in audit['rows'] for i in r['inverted_sample_indices']})
    if max(ids, default=-1)>=len(e): raise ValueError('tet reconstruction differs in size')
    expected=audit['rows'][0]['total']
    lo,hi=v.min(0),v.max(0)
    centers=(t.mean(1)-lo)/np.maximum(hi-lo,1e-12)
    matches=[]
    for r in audit['rows']:
        if r['reference']!='initial_env0' or not r['inverted']: continue
        for i,center in zip(r['inverted_sample_indices'],r['inverted_sample_normalized_centers']):
            matches.append(float(np.linalg.norm(centers[i]-center)))
    out[ident]={'tet_count':len(e),'expected_tet_count':expected,'tetgen_original_count':orig_count,
                'center_error_initial_reference':matches,'quality_percentiles':np.percentile(quality,[0,1,5,50,95,100]).tolist(),
                'inverted_rest_tets':[{'id':i,'quality':float(quality[i]),'quality_percentile':float((quality<=quality[i]).mean()*100),
                    'min_edge_mm':float(edges[i].min()*1000),'volume_mm3':float(vol6[i]/6*1e9),
                    'normalized_center':centers[i].tolist()} for i in ids],
                'method':'TetGen reconstruction plus same Genesis surface split; confirm count and centers before comparing IDs'}
    print(ident,len(e),expected,'center differences',matches,'bad qualities',[(i,round(float(quality[i]),4)) for i in ids],flush=True)
dest=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/tet_quality.json'
dest.write_text(json.dumps(out,indent=2)+'\n')
