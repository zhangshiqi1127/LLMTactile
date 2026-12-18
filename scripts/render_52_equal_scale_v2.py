#!/usr/bin/env python3
"""Render the active 52 candidate geometries at one common orthographic scale."""
from __future__ import annotations
import json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import numpy as np,trimesh
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdShade
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import scripts.render_48_equal_scale as base
R=Path(__file__).resolve().parents[1]; OUT=R/'docs_figs/dataset_52_equal_scale_v2';OUT.mkdir(parents=True,exist_ok=True)
DATA=json.loads((R/'docs/dataset_52_visual_corrected_v1.json').read_text())['objects'];UVFIX={x['id']:R/x['corrected_glb'] for x in json.loads((R/'risk_mvp/assets/expansion_48/squash_uv_corrected_v1/manifest.json').read_text())['objects']};V3={x['id']:x for x in json.loads((R/'docs/dataset_48_parameter_candidates_v3.json').read_text())['objects']};base.PXM=1100.
GROUPS=['局部易损','薄壁与脆弱结构','坚固物体','柔软可压缩'];FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc';FT=ImageFont.truetype(FONT,34);FS=ImageFont.truetype(FONT,19);FN=ImageFont.truetype(FONT,23);FB=ImageFont.truetype(FONT,17)
W,H=640,380; HEADER=140; PW=W*4; PH=HEADER+H*5+45

def face_colors(mesh, fallback=(170,180,180),texture=None):
 try:
  vis=mesh.visual
  material=getattr(vis,'material',None)
  if texture is None and material is not None and getattr(material,'baseColorTexture',None) is None and getattr(material,'image',None) is None:
   factor=getattr(material,'baseColorFactor',None)
   if factor is not None:return np.tile(np.asarray(factor[:3],dtype=float),(len(mesh.faces),1))
  if texture is not None and hasattr(vis,'uv') and vis.uv is not None:vis=trimesh.visual.TextureVisuals(uv=vis.uv,image=texture)
  if hasattr(vis,'to_color'):vis=vis.to_color()
  if vis.kind=='face':return vis.face_colors[:,:3].astype(float)
  if vis.kind=='vertex':return vis.vertex_colors[mesh.faces,:3].astype(float).mean(axis=1)
 except Exception:pass
 return np.tile(np.array(fallback,dtype=float),(len(mesh.faces),1))
def tri_parts(path, fallback=(175,180,185)):
 scene=trimesh.load(path,force='scene',process=False);parts=[]
 for node in scene.graph.nodes_geometry:
  T,key=scene.graph[node];m=scene.geometry[key]
  parts.append((trimesh.transform_points(m.vertices,T),m.faces,face_colors(m,fallback)))
 return parts

def tf(node):
 t=np.eye(4);t[:3,3]=[float(x) for x in node.get('pos','0 0 0').split()]
 if node.get('quat'):
  w,x,y,z=map(float,node.get('quat').split());t[:3,:3]=Rotation.from_quat([x,y,z,w]).as_matrix()
 return t

def mjcf_parts(path):
 rt=ET.parse(path).getroot();compiler=rt.find('compiler');meshdir=compiler.get('meshdir','') if compiler is not None else '';texdir=compiler.get('texturedir','') if compiler is not None else '';assets=rt.find('asset');meshes={n.get('name'):n for n in assets.findall('mesh')};mats={n.get('name'):n for n in assets.findall('material')};textures={n.get('name'):n for n in assets.findall('texture')};parts=[]
 def walk(n,parent):
  T=parent@tf(n)
  if n.tag=='geom' and n.get('group')=='2':
   mi=meshes[n.get('mesh')];mesh=trimesh.load(path.parent/meshdir/mi.get('file'),force='mesh',process=False);scale=np.array([float(x) for x in mi.get('scale','1 1 1').split()]);verts=trimesh.transform_points(mesh.vertices*scale,T)
   mat=mats.get(n.get('material'));image=None
   if mat is not None and mat.get('texture') in textures:
    tex=textures[mat.get('texture')].get('file');tpath=path.parent/texdir/tex
    if tpath.exists():image=Image.open(tpath).convert('RGB')
   colors=face_colors(mesh,(175,181,185),image);parts.append((verts,mesh.faces,colors))
  for child in n:
   if child.tag in ('body','geom'):walk(child,T)
 walk(rt.find('worldbody'),np.eye(4));
 if not parts:raise ValueError(f'no visual geom: {path}')
 return parts

def usd_parts(path,id):
 stage=Usd.Stage.Open(str(path));cache=UsdGeom.XformCache();parts=[]
 defaults={'teacup':(225,225,215),'new_12':(207,224,226),'new_21':(70,144,104),'new_22':(150,157,171)}
 for p in stage.Traverse():
  if not p.IsA(UsdGeom.Mesh) or '__visual_' not in str(p.GetPath()):continue
  img=UsdGeom.Imageable(p)
  if img.ComputeVisibility()=='invisible' or img.ComputePurpose()=='guide':continue
  m=UsdGeom.Mesh(p);v=np.asarray(m.GetPointsAttr().Get(),float);T=np.asarray(cache.GetLocalToWorldTransform(p),float).T;v=trimesh.transform_points(v,T)*UsdGeom.GetStageMetersPerUnit(stage)
  counts=np.asarray(m.GetFaceVertexCountsAttr().Get(),int);idx=np.asarray(m.GetFaceVertexIndicesAttr().Get(),int);corners=[];off=0
  for n in counts:
   for j in range(1,n-1):corners.append([off,off+j,off+j+1])
   off+=n
  corners=np.asarray(corners,dtype=int);faces=idx[corners];colors=np.tile(defaults[id],(len(faces),1)).astype(float)
  # Use each visual submesh's bound base-color image and face-varying UVs if present.
  try:
   material=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0];tex=None
   if material:
    for child in Usd.PrimRange(material.GetPrim()):
     if child.IsA(UsdShade.Shader) and child.GetName() in ('img_basecolor','preview_diffuseColor'):
      t=UsdShade.Shader(child).GetInput('file').Get();tex=t.resolvedPath if t else None
      if tex:break
   uvprim=UsdGeom.PrimvarsAPI(p).GetPrimvar('st');uv=uvprim.ComputeFlattened() if uvprim else None
   if tex and uv is not None and uvprim.GetInterpolation()=='faceVarying' and len(uv)==len(idx):
    uv=np.asarray(uv,float)[corners].mean(axis=1);im=np.asarray(Image.open(tex).convert('RGB'));xx=np.floor(np.mod(uv[:,0],1)*im.shape[1]).astype(int);yy=np.floor((1-np.mod(uv[:,1],1))*(im.shape[0]-1)).astype(int);colors=im[yy,xx,:].astype(float)
  except Exception as e:print('texture warning',id,str(p.GetPath()),str(e),flush=True)
  parts.append((v,faces,colors))
 if not parts:raise ValueError(f'no visual USD meshes {path}')
 return parts

def load(x):
 id=x['id'];path=R/x['geometry']['path'];s=path.suffix.lower();where='candidate geometry';nom=np.asarray(x['geometry']['bbox_mm'],float)
 if id in UVFIX:parts=tri_parts(UVFIX[id]);where='texture UV corrected visual; geometry unchanged'
 elif s=='.usd':parts=usd_parts(path,id)
 elif s=='.xml' and id=='056_tennis_ball':
  m=trimesh.creation.icosphere(subdivisions=4,radius=.03);colors=np.tile(np.array([181,200,40]),(len(m.faces),1));parts=[(m.vertices,m.faces,colors)];where='source sphere radius 30mm; schematic color'
 elif s=='.xml':parts=mjcf_parts(path)
 elif s=='.obj' and id in V3 and id!='new_29':
  # Legacy visual mesh is the same baseline geometry, with texture; check measured extents.
  prev=R/V3[id]['geometry_path'];scene=trimesh.load(prev,force='scene',process=False)
  if np.max(np.abs(np.sort(scene.extents*1000)-np.sort(nom)))<.6:
   parts=tri_parts(prev);where='baseline visual, checked against current extent'
  else:parts=tri_parts(path)
 elif id=='new_29':parts=tri_parts(path,(235,187,38));where='Newton source surface; schematic duck color'
 else:parts=tri_parts(path)
 points=np.concatenate([i[0] for i in parts]);bounds=np.array([points.min(axis=0),points.max(axis=0)]);actual=(bounds[1]-bounds[0])*1000;err=float(np.max(np.abs(np.sort(actual)-np.sort(nom))))
 if err>(3.0 if id=='new_19' else 1.2):raise ValueError(f'{id} visual bounds {actual} != documented {nom} delta {err}')
 center=bounds.mean(axis=0);ex=bounds[1]-bounds[0];theta=math.atan2(base.RIGHT[1],base.RIGHT[0])-(0 if ex[0]>=ex[1] else math.pi/2)
 if id in ('new_28','new_29'):theta=0.
 rot=Rotation.from_euler('z',theta).as_matrix();parts=[((v-center)@rot.T,f,c) for v,f,c in parts]
 return parts,actual,where

def main():
 handparts,hbounds=base.load_hand();hand=base.render(handparts);pages=[];records=[];print('hand bbox mm',((hbounds[1]-hbounds[0])*1000).round(2),flush=True)
 for gi,g in enumerate(GROUPS):
  items=[x for x in DATA if x['group']==g];ph=HEADER+H*math.ceil(len(items)/4)+45;page=Image.new('RGB',(PW,ph),'white');draw=ImageDraw.Draw(page);draw.text((25,15),f'52 个物体 · {g}（{len(items)} 个）',font=FT,fill='#183241');draw.text((28,65),'每格左侧 XHand、右侧当前候选；全图同一正交相机和比例',font=FS,fill='#475e6b');draw.text((28,95),'每个物体可绕竖直轴转动；显示原资产包围盒尺寸，非抓取开口',font=FS,fill='#536c79');xx=PW-220;yy=105;ll=round(.1*base.PXM);draw.line((xx,yy,xx+ll,yy),fill='#223d4c',width=4);draw.line((xx,yy-6,xx,yy+6),fill='#223d4c',width=3);draw.line((xx+ll,yy-6,xx+ll,yy+6),fill='#223d4c',width=3);draw.text((xx,yy-28),'100 mm',font=FS,fill='#223d4c')
  for i,x in enumerate(items):
   col=i%4;row=i//4;px=col*W;py=HEADER+row*H;draw.rounded_rectangle((px+4,py+4,px+W-4,py+H-4),radius=8,fill='#f4f7f8',outline='#dce5e8',width=2)
   parts,actual,where=load(x);img=base.render(parts);ground=py+290;hx=px+152-hand.width//2;ox=px+470-img.width//2
   assert hx>=px and hx+hand.width<px+310 and ox>=px+315 and ox+img.width<px+W and ground-img.height>=py+4,(x['name'],img.size)
   page.paste(hand,(hx,ground-hand.height),hand);page.paste(img,(ox,ground-img.height),img);draw.line((px+12,ground+1,px+W-12,ground+1),fill='#ced9dd',width=2)
   label=x['name'];draw.text((px+16,py+297),label,font=FN,fill='#152c3b');draw.text((px+16,py+326),' × '.join(f'{v:.1f}' for v in actual)+' mm',font=FS,fill='#526b78');mass=x.get('mass_g');draw.text((px+16,py+351),'质量候选 '+(f"{mass['value']:.1f} g" if mass else '未设定'),font=FB,fill='#627886')
   records.append({'id':x['id'],'name':x['name'],'category':g,'candidate_geometry':x['geometry']['path'],'display_source':where,'metadata_bbox_mm':x['geometry']['bbox_mm'],'actual_visual_bbox_mm':actual.round(3).tolist(),'image_bbox_px':img.size,'mass_g':mass['value'] if mass else None});print(g,x['name'],np.round(actual,1),flush=True)
  draw.text((28,ph-32),'同一缩放；图片比较轮廓和尺寸，不代表已验证抓取或仿真动力学。',font=FB,fill='#526b78');file=f'{gi+1:02}_{["local","fragile","rigid","soft"][gi]}.png';page.save(OUT/file,optimize=True);pages.append({'group':g,'path':file,'count':len(items)})
 page_images=[Image.open(OUT/x['path']) for x in pages];overview=Image.new('RGB',(PW*2,max(page_images[0].height+page_images[2].height,page_images[1].height+page_images[3].height)),'white')
 for i,im in enumerate(page_images):overview.paste(im,((i%2)*PW,0 if i<2 else page_images[i-2].height))
 overview.save(OUT/'00_all_52_equal_scale.png',optimize=True)
 manifest={'source':'docs/dataset_52_visual_corrected_v1.json','count':len(records),'projection':'common orthographic camera; no per-object scaling; translation and optional z rotation only','pixels_per_metre':base.PXM,'hand_zero_pose_bbox_mm':((hbounds[1]-hbounds[0])*1000).round(3).tolist(),'pages':pages,'objects':records,'limitations':['Dimensions on cards are measured from the displayed visual asset, not category average. Wood visible bounds differ from recorded candidate bbox by about 2.4 mm.','Transparent/glass/metal surfaces approximate in mesh renderer.','Hand is zero pose; no grasp simulation.','Newton duck source has no linked appearance; displayed in schematic yellow.','Tennis ball source is a 60 mm sphere; visual color is schematic.']};(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');assert len(records)==52 and len({r['id'] for r in records})==52
 print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
