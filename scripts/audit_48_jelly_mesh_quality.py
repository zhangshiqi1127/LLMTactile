#!/usr/bin/env python3
"""Compare tetrahedral mesh quality of the same jelly surface without grasping."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import genesis as gs
from genesis.utils import mesh as gmesh
from genesis.utils.element import split_all_surface_tets

src=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1/jelly_force/dataset48:new_30_smooth32_r33.5_flat3.0.obj'
out=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1/jelly_mesh_quality_saved_surface.json'
m=trimesh.load(src,force='mesh',process=False)
gs.init(backend=gs.cpu,precision='64',logging_level='warning')
result=[]
options=[(20,2e-7,1.1),(25,2e-7,1.1),(30,2e-7,1.1),(25,1e-7,1.1),
         (15,2e-7,1.),(20,2e-7,1.),(15,2e-7,1.2),(20,2e-7,1.2),
         (15,2e-7,1.4),(20,2e-7,1.4)]
for angle,vol,ratio in options:
    try:
        cfg=dict(order=1,minratio=ratio,quality=True,maxvolume=vol,verbose=0,mindihedral=angle,nobisect=False)
        v,t=gmesh.tetrahedralize_mesh(m,cfg)
        v,t=split_all_surface_tets(v,t)
        p=v[t];d=p[:,1:]-p[:,:1]
        vol6=np.abs(np.einsum('ij,ij->i',np.cross(d[:,0],d[:,1]),d[:,2]))
        edges=sum(np.sum((p[:,i]-p[:,j])**2,axis=1) for i in range(4) for j in range(i+1,4))
        q=12*(vol6/2)**(2/3)/edges
        row=dict(mindihedral=angle,minratio=ratio,maxvolume=vol,vertices=len(v),tets=len(t),
                 quality_percentiles=np.percentile(q,[0,0.1,1,5,50,95]).tolist(),
                 below_015=int(np.sum(q<.15)),below_02=int(np.sum(q<.2)),status='ok')
    except Exception as e:
        row=dict(mindihedral=angle,minratio=ratio,maxvolume=vol,status='error',error=f'{type(e).__name__}: {e}')
    result.append(row);out.write_text(json.dumps(result,indent=2)+'\n');print(row,flush=True)
