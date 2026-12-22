#!/usr/bin/env python3
"""Render the current 51-object gallery with a common orthographic metric scale.

Unchanged visual assets reuse the existing equal-scale 43-object render; phone
GLBs and the new plastic bowl are rendered from their active asset paths.
"""
import json, math, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import scripts.render_43_equal_scale_v1 as old
from scripts import render_48_equal_scale as base

def textured_card(path, rot):
 """Keep lettering on long triangles by sampling UVs per pixel at 4x resolution."""
 import trimesh
 sys.path.insert(0,str(ROOT/'scripts/phone_mesh'))
 from mesh import raster, sample_tex
 sys.path.pop(0)
 mesh=trimesh.load(path,force='mesh',process=False)
 xyz=(mesh.vertices-mesh.bounds.mean(axis=0))@rot.T
 xy=xyz@np.stack([base.RIGHT,-base.UP],axis=1)*base.PXM
 xy-=np.floor(xy.min(axis=0))-3
 w,h=np.ceil(xy.max(axis=0)).astype(int)+4
 q=np.column_stack([xy*4,1-xyz@base.DEPTH])
 uv=np.asarray(mesh.visual.uv).copy()
 uv[:,1]=1-uv[:,1]
 depth,coords=raster(q,mesh.faces,mesh.faces,uv,h*4,w*4,True,True)
 rgb=sample_tex(np.asarray(mesh.visual.material.baseColorTexture.convert('RGB')),coords)
 rgba=np.dstack([rgb,(depth<1e5).astype('uint8')*255])
 return Image.fromarray(rgba).resize((w,h),Image.Resampling.LANCZOS)

def main():
 DATA=json.loads((ROOT/'docs/dataset_51_confirmed_v1.json').read_text())['objects']
 PAST=json.loads((ROOT/'docs_figs/dataset_43_equal_scale_v1/manifest.json').read_text())
 OUTPUT=ROOT/'docs_progress/img/dataset_51'
 OUTPUT.mkdir(parents=True,exist_ok=True)
 base.PXM=1100.
 previous={}
 for pg in PAST['pages']:
  image=Image.open(ROOT/'docs_figs/dataset_43_equal_scale_v1'/pg['path']).convert('RGB')
  rows=[x for x in PAST['objects'] if x['category']==pg['group']]
  for i,x in enumerate(rows):
   left=(i%4)*old.W;top=old.HEADER+(i//4)*old.H
   previous[x['id']]=image.crop((left+4,top+4,left+old.W-4,top+293))
 handparts,hbounds=base.load_hand();hand=base.render(handparts)
 records=[]
 for obj in DATA:
  id=obj['id'];bbox=np.array(obj['parameters']['bbox_mm']['value'],float)
  if not obj.get('source_package') and id in previous:
   image=previous[id].copy();method='沿用同一资产的旧版等比例渲染'
  else:
   path=ROOT/obj['asset_paths']['path']
   if obj.get('source_package'):
    parts=old.tri_parts(path)
    # Reconstructed GLB uses +Y up; transform to +Z up, without scaling.
    axis=Rotation.from_euler('x',90,degrees=True).as_matrix()
    parts=[(v@axis.T,f,c) for v,f,c in parts];method='手机重建 GLB；Y 轴朝上转换为 Z 轴朝上'
   else:
    parts=old.mjcf_parts(path);method='当前 MuJoCo 外观几何'
   pts=np.concatenate([p[0] for p in parts]);bounds=np.array([pts.min(axis=0),pts.max(axis=0)]);actual=(bounds[1]-bounds[0])*1000
   assert np.max(np.abs(np.sort(actual)-np.sort(bbox)))<1.5,(id,actual,bbox)
   center=bounds.mean(axis=0);ex=bounds[1]-bounds[0]
   theta=math.atan2(base.RIGHT[1],base.RIGHT[0])-(0 if ex[0]>=ex[1] else math.pi/2)
   if id=='new_21':theta+=math.radians(32)  # show pump spout
   rot=Rotation.from_euler('z',theta).as_matrix()
   if obj['asset_paths'].get('textured_obj') and obj.get('source_package'):
    picture=textured_card(path,rot@axis)
   else:
    picture=base.render([((v-center)@rot.T,f,c) for v,f,c in parts])
   image=Image.new('RGB',(old.W-8,289),'#f4f7f8')
   ground=286;hx=148-hand.width//2;ox=466-picture.width//2
   if hx<0 or ox<310 or ox+picture.width>image.width or picture.height>ground:raise ValueError((id,picture.size,hx,ox))
   image.paste(hand,(hx,ground-hand.height),hand);image.paste(picture,(ox,ground-picture.height),picture)
  image.save(OUTPUT/f'{id}.webp','WEBP',quality=88,method=4)
  records.append({'id':id,'name':obj['name'],'group':obj['group'],'image':f'{id}.webp','visual_source':obj['asset_paths']['path'],'method':method,'bbox_mm':bbox.tolist()})
  print(id,obj['name'],method,flush=True)
 assert len(records)==51 and len({o['id'] for o in records})==51
 (OUTPUT/'manifest.json').write_text(json.dumps({'source':'docs/dataset_51_confirmed_v1.json','scale':'所有卡片相同正交投影，1100 像素/米；左侧为 XHand 零位姿','objects':records},ensure_ascii=False,indent=2)+'\n')

if __name__ == '__main__':
 main()
