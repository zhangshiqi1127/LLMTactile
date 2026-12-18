#!/usr/bin/env python3
"""Inspect alternate jelly tetrahedralizations without changing simulator assets."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'ur7e_xhand_sim')]
import genesis as gs
from genesis.utils import mesh as mu
from genesis.utils.element import split_all_surface_tets
from platform_asset import TABLE_TOP_Z
from risk_mvp.scene import OBJECT_XY

gs.init(backend=gs.cpu,precision='64',logging_level='warning')
p=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1/jelly_smooth32_60hz/dataset48:new_30_smooth32_r33.5_flat3.0.obj'
m=trimesh.load(p,force='mesh',process=False)
data={}
for name,quality in [('baseline',dict(mindihedral=10,nobisect=True)),('refined_boundary',dict(mindihedral=20,nobisect=False))]:
    cfg=dict(order=1,minratio=1.1,quality=True,maxvolume=2e-7,verbose=0,**quality)
    v,e=mu.tetrahedralize_mesh(m,cfg)
    v+=np.array([*OBJECT_XY,TABLE_TOP_Z+m.extents[2]/2+.0003])
    v,e=split_all_surface_tets(v,e)
    t=v[e];a=t[:,1:]-t[:,:1]
    vol=np.abs(np.einsum('ij,ij->i',np.cross(a[:,0],a[:,1]),a[:,2]))
    edge=np.stack([np.linalg.norm(t[:,i]-t[:,j],axis=1) for i in range(4) for j in range(i+1,4)],axis=1)
    q=12*(vol/2)**(2/3)/np.sum(edge**2,axis=1)
    data[name]={'config':cfg,'vertices':len(v),'tets':len(e),'quality_percentiles':np.percentile(q,[0,1,5,50,95]).tolist()}
    print(name, data[name], flush=True)
dest=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/jelly_tet_alternatives.json'
dest.write_text(json.dumps(data,indent=2)+'\n')
