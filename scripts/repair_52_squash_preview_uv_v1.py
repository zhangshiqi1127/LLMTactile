#!/usr/bin/env python3
"""Create isolated texture-corrected Squash previews without modifying source assets."""
import hashlib,json
from pathlib import Path
import numpy as np,trimesh
R=Path(__file__).resolve().parents[1];data=json.loads((R/'docs/dataset_52_damage_review_v2.json').read_text())['objects'];out=R/'risk_mvp/assets/expansion_48/squash_uv_corrected_v1';out.mkdir(parents=True,exist_ok=True);rec=[]
for x in data:
 path=R/x['geometry']['path'];
 if path.suffix!='.glb' or 'squash_' not in str(path):continue
 m=trimesh.load(path,force='mesh',process=False);uv=np.asarray(m.visual.uv).copy();assert uv.shape==(len(m.vertices),2);m.visual.uv=np.column_stack((uv[:,0],1-uv[:,1]));file=out/(x['id']+'.glb');m.export(file);check=trimesh.load(file,force='mesh',process=False);assert np.allclose(check.vertices,m.vertices,atol=1e-8) and np.array_equal(check.faces,m.faces) and np.allclose(check.visual.uv,m.visual.uv,atol=1e-6)
 rec.append({'id':x['id'],'name':x['name'],'original_decoded_glb':str(path.relative_to(R)),'corrected_glb':str(file.relative_to(R)),'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'change':'vertical texture-coordinate correction only; geometry and face indexing preserved'});print(x['id'],flush=True)
assert len(rec)==18
(out/'manifest.json').write_text(json.dumps({'source':'docs/dataset_52_damage_review_v2.json','objects':rec,'limitations':'Texture-only variants; material parameters, tet meshes and existing runtime not modified.'},ensure_ascii=False,indent=2)+'\n')
