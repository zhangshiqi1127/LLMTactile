"""Render 48 current visual meshes next to the same zero-pose XHand at equal metric scale.

Pure mesh rendering / forward kinematics; no simulator, no scene physics, no experiment.
"""
from __future__ import annotations
import json,math,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs_figs/dataset_48_equal_scale_v1'
URDF=ROOT/'ur7e_xhand_sim/sources/xhand/urdf/xhand_right.urdf'
HAND_MESHES=URDF.parent.parent/'meshes'
DATA=json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v1.json').read_text())['objects']
V3={x['id']:x for x in json.loads((ROOT/'docs/dataset_48_parameter_candidates_v3.json').read_text())['objects']}
GROUPS=['局部易损','薄壁与脆弱结构','坚固物体','柔软可压缩']
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
FT=ImageFont.truetype(FONT,40); FH=ImageFont.truetype(FONT,23); FN=ImageFont.truetype(FONT,26); FS=ImageFont.truetype(FONT,20); FF=ImageFont.truetype(FONT,18)
TILE_W,TILE_H=720,438
PXM=1400.0
# One fixed orthographic camera. The x/y basis has no per-object zoom.
RIGHT=np.array([0.5, math.sqrt(3)/2, 0.0])
DEPTH0=np.array([math.sqrt(3)/2,-0.5,0.0])
UP=.97*np.array([0.,0.,1.])-.2431049*DEPTH0
DEPTH=.97*DEPTH0+.2431049*np.array([0.,0.,1.])

def transform_origin(node):
 T=np.eye(4)
 if node is not None:
  T[:3,:3]=Rotation.from_euler('xyz',[float(s) for s in node.get('rpy','0 0 0').split()]).as_matrix()
  T[:3,3]=[float(s) for s in node.get('xyz','0 0 0').split()]
 return T

def load_hand():
 rt=ET.parse(URDF).getroot();world={'right_hand_link':np.eye(4)};joints=list(rt.findall('joint'))
 while joints:
  more=[]
  for j in joints:
   pa=j.find('parent').get('link');ch=j.find('child').get('link')
   if pa not in world:more.append(j);continue
   # All revolute joint positions 0 rad; standard parent->joint transform.
   world[ch]=world[pa]@transform_origin(j.find('origin'))
  if len(more)==len(joints):raise ValueError('disconnected hand URDF')
  joints=more
 parts=[]
 for link in rt.findall('link'):
  name=link.get('name')
  # Tiny geometry for URDF endpoint/reference frames is not physical skin.
  if name.endswith('_tip') or name=='right_hand_ee_link':continue
  for visual in link.findall('visual'):
   ref=visual.find('./geometry/mesh')
   if ref is None:continue
   file=HAND_MESHES/Path(ref.get('filename')).name
   mesh=trimesh.load(file,force='mesh',process=False)
   vertices=trimesh.transform_points(mesh.vertices,world[name]@transform_origin(visual.find('origin')))
   # Two neutral grey tones make segments legible; the geometry is the project mesh.
   base=np.array([94.,114.,128.]) if name.endswith('link2') else np.array([64.,84.,99.])
   colors=np.repeat(base[None,:],len(mesh.faces),axis=0)
   parts.append((vertices,mesh.faces,colors))
 assert len(parts)==24
 xyz=np.concatenate([p[0] for p in parts]);bounds=np.array([xyz.min(axis=0),xyz.max(axis=0)])
 return parts,bounds

def load_object(item):
 path=ROOT/V3[item['id']]['geometry_path'];scene=trimesh.load(path,force='scene',process=False);parts=[]
 measured=(scene.bounds[1]-scene.bounds[0])*1000
 wanted=np.asarray(item['bbox_mm']);err=np.max(np.abs(measured-wanted))
 if err>.25:raise ValueError(f"{item['name']} asset size mismatch {measured} != {wanted}")
 center=scene.bounds.mean(axis=0)
 # Display long horizontal axis toward the camera-right direction. Rotation only,
 # applied about vertical z: shape and all metric dimensions are unchanged.
 ex=scene.extents
 theta=math.atan2(RIGHT[1],RIGHT[0]) - (0 if ex[0]>=ex[1] else math.pi/2)
 rot=Rotation.from_euler('z',theta).as_matrix()
 # Flip the two characters as their source backs otherwise face the viewer.
 if item['name'] in {'橡胶鸭','小毛绒兔'}:rot=Rotation.from_euler('z',theta+math.pi).as_matrix()
 for node in scene.graph.nodes_geometry:
  T,key=scene.graph[node];mesh=scene.geometry[key]
  vertices=(trimesh.transform_points(mesh.vertices,T)-center)@rot.T
  f=mesh.faces
  try:
   vis=mesh.visual.to_color() if hasattr(mesh.visual,'to_color') else mesh.visual
   if vis.kind=='face':colors=vis.face_colors[:,:3].astype(float)
   else:colors=vis.vertex_colors[f,:3].astype(float).mean(axis=1)
  except Exception:
   mat=getattr(mesh.visual,'material',None);base=getattr(mat,'baseColorFactor',None)
   colors=np.tile(np.asarray((base if base is not None else [175.,181.,186.])[:3],dtype=float),(len(f),1))
  parts.append((vertices,f,colors))
 return parts,measured

def render(parts):
 tri_list=[];colors_list=[]
 for vertices,faces,colors in parts:
  proj=np.stack([vertices@RIGHT,vertices@UP,vertices@DEPTH],axis=1)
  tri=proj[faces]
  n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm=np.linalg.norm(n,axis=1)
  shade=.68+.32*np.abs(n[:,2])/(norm+1e-12)
  tri_list.append(tri);colors_list.append(np.clip(colors*shade[:,None],0,255).astype(np.uint8))
 tri=np.concatenate(tri_list);colors=np.concatenate(colors_list);xy=tri[:,:,:2]*PXM
 left=math.floor(float(xy[:,:,0].min()))-3;right=math.ceil(float(xy[:,:,0].max()))+3
 bottom=math.floor(float(xy[:,:,1].min()))-3;top=math.ceil(float(xy[:,:,1].max()))+3
 w,h=right-left+1,top-bottom+1
 if w>340 or h>320:raise ValueError(f'projected mesh too large for same-scale tile: {w}x{h}')
 im=Image.new('RGBA',(w,h),(0,0,0,0));d=ImageDraw.Draw(im)
 for i in np.argsort(tri[:,:,2].mean(axis=1)):
  points=[(int(round(x-left)),int(round(top-y))) for x,y in xy[i]]
  d.polygon(points,fill=tuple(int(x) for x in colors[i])+(255,))
 return im

def title_bar(draw,group):
 draw.text((30,18),f'48 个物体 · {group}',font=FT,fill='#162d3d')
 draw.text((32,73),'每张卡片：左侧为同一个 XHand 零位姿，右侧为物体；所有卡片使用相同正交比例',font=FH,fill='#4c6170')
 draw.text((32,107),'物体可绕竖直轴旋转以显示长边；并排不是抓取姿态。尺寸为原始 XYZ 包围盒。',font=FS,fill='#657785')
 # 100 mm metric bar horizontal in the plane of the image.
 x,y=2490,105;length=round(.1*PXM)
 draw.line((x,y,x+length,y),fill='#223d4c',width=4)
 draw.line((x,y-7,x,y+7),fill='#223d4c',width=3);draw.line((x+length,y-7,x+length,y+7),fill='#223d4c',width=3)
 draw.text((x,y-35),'100 mm',font=FS,fill='#223d4c')

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 hp,hb=load_hand();hand=render(hp)
 print('HAND size xyz mm:',np.round((hb[1]-hb[0])*1000,2),'pixel bbox:',hand.size,flush=True)
 pages=[]
 for gi,group in enumerate(GROUPS,1):
  group_rows=[r for r in DATA if r['group']==group];assert len(group_rows)==12
  page=Image.new('RGB',(TILE_W*4,150+TILE_H*3+68),'white');d=ImageDraw.Draw(page);title_bar(d,group)
  for i,r in enumerate(group_rows):
   x=(i%4)*TILE_W;y=150+(i//4)*TILE_H
   d.rounded_rectangle((x+5,y+5,x+TILE_W-5,y+TILE_H-5),radius=8,fill='#f4f7f8',outline='#dce5e8',width=2)
   parts,measured=load_object(r);obj=render(parts)
   # Same PXM / same camera for every hand and object; only translation changes.
   ground=y+320
   hx=x+170-hand.width//2;ox=x+535-obj.width//2
   if hx< x+8 or hx+hand.width>x+350 or ox<x+350 or ox+obj.width>x+TILE_W-8:
    raise ValueError(f"horizontal overflow {r['name']} hand={hand.width} obj={obj.width}")
   if ground-hand.height<y+20 or ground-obj.height<y+20:raise ValueError(f"vertical overflow {r['name']}")
   page.paste(hand,(hx,ground-hand.height),hand);page.paste(obj,(ox,ground-obj.height),obj)
   d.line((x+15,ground+1,x+TILE_W-15,ground+1),fill='#ced9dd',width=2)
   d.text((x+20,y+330),r['name'],font=FN,fill='#142c3c')
   d.text((x+20,y+366),'×'.join(f'{a:.1f}' for a in r['bbox_mm'])+' mm',font=FS,fill='#526b78')
   d.text((x+20,y+391),f"质量候选 {r['mass_g']['value']:g} g"+('（待核体积）' if r['mass_g']['needs_geometry_review'] else '')+('；卷径约 17 mm' if r['id']=='new_14' else ''),font=FF,fill='#6a7d86')
   print(gi,i+1,r['name'],'model',np.round(measured,2).tolist(),'render',obj.size,flush=True)
  d.text((30,page.height-45),'统一比例；XHand 手部零关节角模型，参考框架末端标记不绘制；实际可抓性取决于姿态与接触。',font=FS,fill='#506573')
  filename=f'{gi:02}_{["local","fragile","rigid","soft"][gi-1]}.png';page.save(OUT/filename,optimize=True)
  pages.append({'group':group,'file':filename,'count':len(group_rows)})
 thumb_w=1440;thumb_h=round((150+TILE_H*3+68)*thumb_w/(TILE_W*4))
 overview=Image.new('RGB',(thumb_w*2,thumb_h*2),'white')
 for i,p in enumerate(pages):
  im=Image.open(OUT/p['file']);im.thumbnail((thumb_w,thumb_h),Image.Resampling.LANCZOS)
  overview.paste(im,((i%2)*thumb_w,(i//2)*thumb_h))
 overview.save(OUT/'00_all_48_overview.png',optimize=True)
 meta={'units':'m','px_per_metre':PXM,'hand_zero_pose_bbox_mm':np.round((hb[1]-hb[0])*1000,3).tolist(),
       'camera':'orthographic, common rotation and scale; objects may be rotated around vertical for legibility',
       'hand_urdf':str(URDF.relative_to(ROOT)),'zero_joint_angles_rad':0,'object_count':len(DATA),'pages':pages}
 (OUT/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
 print('SAVED',OUT,flush=True)
if __name__=='__main__':main()
