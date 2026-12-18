#!/usr/bin/env python3
"""Retrieve one preview, source simulation mesh and metadata per new Squash category."""
import concurrent.futures,csv,hashlib,io,json,sys,urllib.request,zipfile
from pathlib import Path
import DracoPy,numpy as np,trimesh
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from scripts.download_squash_sim_meshes_v1 import RangeReader
from scripts.prepare_squash_reconstruction_v1 import glb_parts,view
D=R/'risk_mvp/assets/expansion_48/squash_extra_final_v1';D.mkdir(parents=True,exist_ok=True)
catalog=json.loads((R/'risk_mvp/assets/expansion_48/squash_v1/models.json').read_text())
props={r['class_name']:r for r in csv.DictReader(open(R/'docs/squash_class_properties_v1.csv'))}
classes=['carrot','corn','onion','artichoke','star fruit','dragon fruit']
def one(name):
 try:
  id=catalog[name][0];out=D/id;out.mkdir(exist_ok=True); url=f'https://cave.cs.columbia.edu/old/databases/squash/explore/models/{id}.glb'; p=out/'preview.glb'
  if not p.exists():
   with urllib.request.urlopen(url,timeout=90) as f:p.write_bytes(f.read())
  assert p.read_bytes()[:4]==b'glTF'
  with zipfile.ZipFile(RangeReader()) as z:
   for rel in ['metadata.json','sim/mesh.obj']:
    q=out/Path(rel).name
    if not q.exists():q.write_bytes(z.read(f"meshes/{name.replace(' ', '')}/{id.replace('star-fruit', 'starfruit').replace('dragon-fruit', 'dragonfruit')}/{rel}"))
  doc,b=glb_parts(p); prim=doc['meshes'][0]['primitives'][0];dec=DracoPy.decode(view(doc,b,prim['extensions']['KHR_draco_mesh_compression']['bufferView']));tex=doc['textures'][doc['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']];ii=tex.get('source',tex.get('extensions',{}).get('EXT_texture_webp',{}).get('source'));im=Image.open(io.BytesIO(view(doc,b,doc['images'][ii]['bufferView']))).convert('RGB'); trimesh.Trimesh(vertices=dec.points,faces=dec.faces,visual=trimesh.visual.TextureVisuals(uv=np.asarray(dec.tex_coord),image=im),process=False).export(out/'preview_decoded.glb')
  m=trimesh.load(out/'mesh.obj',force='mesh',process=True);v=float(m.volume*1e6);rho=float(props[name]['apparent_density_kg_m3']);result={'id':id,'class_name':name,'source':'https://cave.cs.columbia.edu/repository/Squash/downloads','mesh_path':str((out/'mesh.obj').relative_to(R)),'preview_path':str((out/'preview_decoded.glb').relative_to(R)),'bbox_mm':(1000*m.extents).round(3).tolist(),'volume_cm3':v,'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'mesh_density_mass_g':round(v*rho/1000,3) if m.is_watertight and m.volume>0 else None,'class_parameters':{k:float(props[name][k]) for k in ['mass_g','E_kPa','E_p05_kPa','E_p95_kPa','mu_amontons','apparent_density_kg_m3']},'metadata':json.loads((out/'metadata.json').read_text()),'files':{str(q.relative_to(R)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [p,out/'mesh.obj',out/'metadata.json',out/'preview_decoded.glb']}}
  print(id,json.dumps({k:result[k] for k in ['bbox_mm','volume_cm3','watertight','mesh_density_mass_g','class_parameters']},ensure_ascii=False),flush=True);return result
 except Exception as e:
  print(name,'ERROR',repr(e),flush=True);return {'class_name':name,'error':repr(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e: data=list(e.map(one,classes))
(D/'manifest.json').write_text(json.dumps({'objects':data},ensure_ascii=False,indent=2)+'\n')
