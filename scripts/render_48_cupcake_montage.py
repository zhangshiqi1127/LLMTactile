#!/usr/bin/env python3
"""A few actual rendered frames from the recorded cupcake release."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1/cupcake_release_v2'
data=np.load(out/'geometry_audit.npz');stages=data['frame_stages']
gif=Image.open(out/'grasp_release.gif')
if gif.n_frames!=len(stages):raise ValueError('camera frames and sampled geometry are not aligned')
last=lambda stage:int(np.flatnonzero(stages==stage)[-1])
items=[(0,'Before grasp'),(last('grasp'),'End of grasp'),(last('lower'),'Lowered'),(last('released'),'After release')]
w,h=gif.size;labelh=28
canvas=Image.new('RGB',(w*2,(h+labelh)*2),'white')
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(fontpath,18) if Path(fontpath).exists() else ImageFont.load_default()
d=ImageDraw.Draw(canvas)
for k,(index,label) in enumerate(items):
    x=(k%2)*w;y=(k//2)*(h+labelh)
    d.text((x+8,y+3),label,fill='black',font=font)
    gif.seek(index);canvas.paste(gif.convert('RGB'),(x,y+labelh))
canvas.save(out/'grasp_release_montage.png')
print(out/'grasp_release_montage.png')
