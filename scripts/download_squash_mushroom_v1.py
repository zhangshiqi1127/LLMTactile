#!/usr/bin/env python3
"""Acquire five Squash mushroom previews and official simulation surfaces by range."""
import concurrent.futures,hashlib,io,json,sys,urllib.request,zipfile
from pathlib import Path
import numpy as np,trimesh
import DracoPy
from PIL import Image
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from scripts.download_squash_sim_meshes_v1 import RangeReader
from scripts.prepare_squash_reconstruction_v1 import glb_parts,view
D=R/'risk_mvp/assets/expansion_48/squash_mushroom_v1';D.mkdir(parents=True,exist_ok=True)
def one(name):
 out=D/name;out.mkdir(exist_ok=True);url=f'https://cave.cs.columbia.edu/old/databases/squash/explore/models/{name}.glb';f=out/'preview.glb'
 if not f.exists():
  with urllib.request.urlopen(url,timeout=90) as resp:f.write_bytes(resp.read())
 assert f.read_bytes()[:4]==b'glTF'
 with zipfile.ZipFile(RangeReader()) as z:
  for rel in ['metadata.json','sim/mesh.obj']:
   p=out/Path(rel).name
   if not p.exists():p.write_bytes(z.read(f'meshes/mushroom/{name}/{rel}'))
 doc,binary=glb_parts(f);prim=doc['meshes'][0]['primitives'][0];dec=DracoPy.decode(view(doc,binary,prim['extensions']['KHR_draco_mesh_compression']['bufferView']));ref=doc['textures'][doc['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']];ii=ref.get('source',ref.get('extensions',{}).get('EXT_texture_webp',{}).get('source'));im=Image.open(io.BytesIO(view(doc,binary,doc['images'][ii]['bufferView']))).convert('RGB');visual=trimesh.visual.TextureVisuals(uv=np.asarray(dec.tex_coord),image=im);trimesh.Trimesh(vertices=dec.points,faces=dec.faces,visual=visual,process=False).export(out/'preview_decoded.glb')
 mesh=trimesh.load(out/'mesh.obj',force='mesh',process=True);rec={'id':name,'source':'https://cave.cs.columbia.edu/repository/Squash/downloads','bbox_mm':(mesh.extents*1000).round(3).tolist(),'volume_cm3':float(mesh.volume*1e6),'watertight':bool(mesh.is_watertight),'winding_consistent':bool(mesh.is_winding_consistent),'faces':len(mesh.faces),'metadata':json.loads((out/'metadata.json').read_text()),'files':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [f,out/'mesh.obj',out/'metadata.json',out/'preview_decoded.glb']}};print(name,rec['bbox_mm'],rec['volume_cm3'],rec['watertight'],flush=True);return rec
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as e:out=list(e.map(one,[f'mushroom-{i}' for i in range(1,6)]))
(D/'manifest.json').write_text(json.dumps({'objects':out},ensure_ascii=False,indent=2)+'\n')
