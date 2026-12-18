#!/usr/bin/env python3
"""Render downloaded candidate visuals with their unmodified source physics."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import mujoco, numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];D=R/'risk_mvp/assets/expansion_48/simsure_candidates_v4';O=R/'docs_figs/dataset_48_sources_v4';O.mkdir(parents=True,exist_ok=True)
ids=['physxverse/647db6bb1a13494eb685da0d4ebcab84','physxverse/209cb9da0ea64cba916182f29393ca1a','physxverse/32043517c1ae4d01b2fb254cde3dc77d','physxverse/077ca586c28d41628d2eb637f6fa443c','physxverse/0d7cdb8a632a4a099fc1584fbc212463','objaverse_art/a8acd0e15eca43959a656716a17577cb','objaverse_art/76033605d5634137b7b1d99c60c9f3c7']
labels=['Filled cone','Cone candidate','Macaron','Biscuit','Gingerbread','Water bottle','Pencil sharpener']
out=Image.new('RGB',(1200,1260),'#eeeeee'); draw=ImageDraw.Draw(out)
for i,(id,label) in enumerate(zip(ids,labels)):
 p=D/id/'sim/fixed_main/model_visual.xml'; m=mujoco.MjModel.from_xml_path(str(p));m.vis.headlight.ambient[:]=[0.8,0.8,0.8];m.vis.headlight.diffuse[:]=[0.7,0.7,0.7];d=mujoco.MjData(m);mujoco.mj_forward(m,d);cam=mujoco.MjvCamera();mujoco.mjv_defaultFreeCamera(m,cam);cam.lookat[:]=m.stat.center;cam.distance=max(float(m.stat.extent)*2.1,.1);cam.azimuth=135;cam.elevation=-22
 with mujoco.Renderer(m,height=360,width=400) as renderer:
  renderer.update_scene(d,camera=cam);frame=Image.fromarray(renderer.render())
 x=(i%3)*400;y=(i//3)*420;out.paste(frame,(x,y+35));draw.text((x+8,y+7),label,fill='black')
out.save(O/'simsure_candidates.png');print(O/'simsure_candidates.png')
