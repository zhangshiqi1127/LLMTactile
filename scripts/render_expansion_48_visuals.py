"""Offline contact sheet for the 32 prepared appearance-only models.

Uses triangle painter rendering; no physics simulation or experiments.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'risk_mvp/assets/expansion_48/visual_v1/manifest.json'
OUT=ROOT/'docs_figs/dataset_48_appearance_v1.png'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
font_title=ImageFont.truetype(FONT,36)
font_group=ImageFont.truetype(FONT,27)
font_name=ImageFont.truetype(FONT,22)
font_info=ImageFont.truetype(FONT,16)
font_footer=ImageFont.truetype(FONT,18)
W,H=320,345


def tile(record):
    scene=trimesh.load(ROOT/record['visual_file'],force='scene',process=False)
    parts=[]
    center = scene.bounds.mean(axis=0)
    # Turn character toys toward the camera for the review sheet only.
    flip = record['name'] in {'橡胶鸭', '小毛绒兔'}
    for node in scene.graph.nodes_geometry:
        transform,g=scene.graph[node];m=scene.geometry[g]
        v=trimesh.transform_points(m.vertices,transform);f=m.faces
        if flip: v = (v-center) * np.array([-1.,-1.,1.]) + center
        try:
            visual=m.visual.to_color() if hasattr(m.visual,'to_color') else m.visual
            if visual.kind=='face':colors=visual.face_colors[:,:3].astype(float)
            else: colors=visual.vertex_colors[f,:3].astype(float).mean(axis=1)
        except Exception:
            material=getattr(m.visual,'material',None); base=getattr(material,'baseColorFactor',None)
            if base is None: base=[175.,181.,186.,255.]
            colors=np.tile(np.asarray(base[:3],dtype=float),(len(f),1))
        parts.append((v,f,colors))
    bounds=scene.bounds;center=(bounds[0]+bounds[1])/2
    right=np.array([.8,.6,0.]);depth=np.array([-.6,.8,0.]);up=np.array([0.,0.,1.]);vu=.91*up-.41*depth;depth=.91*depth+.41*up
    tris=[];cols=[]
    for v,f,c in parts:
        v=v-center;proj=np.stack([v@right,v@vu,v@depth],axis=1);tri=proj[f]
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm=np.linalg.norm(normal,axis=1)
        shade=.70+.30*np.abs(normal[:,2])/(norm+1e-12)
        tris.append(tri);cols.append(np.clip(c*shade[:,None],0,255).astype(np.uint8))
    tri=np.concatenate(tris);col=np.concatenate(cols);order=np.argsort(tri[:,:,2].mean(axis=1))
    xy=tri[:,:,:2];dims=np.ptp(xy.reshape(-1,2),axis=0)
    scale=min(260/max(dims[0],1e-9),224/max(dims[1],1e-9));xy=xy*scale
    mid=(xy.reshape(-1,2).max(axis=0)+xy.reshape(-1,2).min(axis=0))/2;xy-=mid
    im=Image.new('RGB',(W,H),'#f2f5f7');d=ImageDraw.Draw(im)
    for i in order:
        p=[(int(W/2+x),int(128-y)) for x,y in xy[i]]
        d.polygon(p,fill=tuple(int(k) for k in col[i]))
    d.text((12,259),record['name'],font=font_name,fill='#102333')
    sizes=('直径约 17 × 长 93 mm' if record['name']=='粗蛋卷' else ' × '.join(str(int(round(x))) for x in record['size_xyz_mm'])+' mm')
    d.text((12,294),sizes,font=font_info,fill='#54636e')
    d.text((12,318),f"{record['slot']:02}",font=font_info,fill='#8a969e')
    return im


def main():
    records=json.loads(MANIFEST.read_text())['objects'];assert len(records)==32
    top=104; row_h=H+51; canvas=Image.new('RGB',(W*8,top+row_h*4+75),'white');d=ImageDraw.Draw(canvas)
    d.text((24,16),'48 物体扩充｜32 个新增物体外观',font=font_title,fill='#102333')
    d.text((25,69),'每个物体独立放大以便观察；下方为当前视觉模型包围盒尺寸（毫米）',font=font_footer,fill='#51626d')
    for row in range(4):
        y=top+row*row_h; group=records[row*8]['category']
        d.text((15,y+8),group,font=font_group,fill='#245b62')
        for col in range(8):
            rec=records[row*8+col]; im=tile(rec);canvas.paste(im,(col*W,y+47))
            print(rec['slot'],rec['name'],flush=True)
    d.text((25,top+row_h*4+18),'仅外观和暂定尺寸；未验证抓取、碰撞、材料或损坏。',font=font_footer,fill='#51626d')
    OUT.parent.mkdir(parents=True,exist_ok=True);canvas.save(OUT)
    print('SAVED',OUT,flush=True)


if __name__=='__main__':main()
