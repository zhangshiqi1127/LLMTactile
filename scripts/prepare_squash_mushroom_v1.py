#!/usr/bin/env python3
"""Prepare Squash mushroom source geometry for independent FEM review."""
import json,hashlib
from pathlib import Path
import numpy as np,trimesh,tetgen
R=Path(__file__).resolve().parents[1];D=R/'risk_mvp/assets/expansion_48/squash_mushroom_v1/mushroom-1';m=trimesh.load(D/'mesh.obj',force='mesh',process=True);assert m.is_watertight and m.is_winding_consistent and m.volume>0
v,t,*_=tetgen.TetGen(np.asarray(m.vertices,dtype=float),np.asarray(m.faces,dtype=np.int32)).tetrahedralize(switches='pq1.5/5a0.00000005Q');v=np.asarray(v);t=np.asarray(t);d=np.linalg.det(np.stack([v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]],v[t[:,3]]-v[t[:,0]]],axis=1))/6;ratio=float(d.sum()/m.volume);assert np.isfinite(d).all() and (d>0).all() and abs(ratio-1)<.001
out=D/'candidate_tets.npz';np.savez_compressed(out,vertices_m=v,tetrahedra=t);report={'source':'https://cave.cs.columbia.edu/repository/Squash/downloads','id':'mushroom-1','bbox_mm':(m.extents*1000).tolist(),'volume_cm3':float(m.volume*1e6),'nodes':len(v),'tetrahedra':len(t),'min_tet_volume_m3':float(d.min()),'volume_ratio':ratio,'tets_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'static_check':'positive tetrahedra and volume match','limitations':'simulation mesh static check only; Genesis FEM and grasp dynamics not validated'};(D/'tet_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))
