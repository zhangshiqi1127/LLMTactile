#!/usr/bin/env python3
"""Prepare candidate tetrahedra, then check source-volume consistency; no dynamic claims."""
import json,hashlib
from pathlib import Path
import numpy as np,trimesh,tetgen
R=Path(__file__).resolve().parents[1];D=R/'risk_mvp/assets/expansion_48/squash_extra_final_v1';data=json.loads((D/'manifest.json').read_text())
for obj in data['objects']:
 if 'error' in obj:continue
 try:
  out=D/obj['id'];
  if (out/'tet_audit.json').exists():
   print(obj['id'],'cached',flush=True);continue
  m=trimesh.load(out/'mesh.obj',force='mesh',process=True);assert m.is_watertight and m.is_winding_consistent and m.volume>0
  v,t,*_=tetgen.TetGen(np.asarray(m.vertices,dtype=float),np.asarray(m.faces,dtype=np.int32)).tetrahedralize(switches='pq1.5/5a0.00000005Q');v=np.asarray(v);t=np.asarray(t);d=np.linalg.det(np.stack([v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]],v[t[:,3]]-v[t[:,0]]],axis=1))/6;ratio=float(d.sum()/m.volume);assert np.isfinite(d).all() and (d>0).all() and abs(ratio-1)<.001
  path=out/'candidate_tets.npz';np.savez_compressed(path,vertices_m=v,tetrahedra=t);a={'id':obj['id'],'nodes':len(v),'tetrahedra':len(t),'bbox_mm':obj['bbox_mm'],'volume_cm3':obj['volume_cm3'],'min_tet_volume_m3':float(d.min()),'volume_ratio':ratio,'tets_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'static_check':'positive tetrahedra, volume matches source','limitations':'FEM contact, dynamics, and grasp untested'};(out/'tet_audit.json').write_text(json.dumps(a,indent=2)+'\n');print(obj['id'],len(v),len(t),flush=True)
 except Exception as e:print(obj['id'],'FAILED',repr(e),flush=True)
