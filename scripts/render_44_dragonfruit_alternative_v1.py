#!/usr/bin/env python3
"""Compare original and alternative scanned dragonfruit at equal visual scale."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts import render_43_equal_scale_v1 as visual
from scripts import render_48_equal_scale as base

ROOT=Path(__file__).resolve().parents[1]
items=json.loads((ROOT/'docs/dataset_44_candidates_confirmed_v1.json').read_text())['objects']
old=next(x for x in items if x['id']=='ext_006_dragonfruit')
paths=[ROOT/old['geometry']['path'],ROOT/'outputs/risk_mvp/dataset44_alternative_instances_v1/dragon-fruit-2/preview_decoded_uv.glb']
base.PXM=1100.
imgs=[];extents=[]
for p in paths:
    parts=visual.tri_parts(p);pts=np.concatenate([a for a,_,_ in parts]);center=(pts.min(axis=0)+pts.max(axis=0))/2
    extents.append((np.ptp(pts,axis=0)*1000).tolist())
    imgs.append(base.render([(v-center,f,c) for v,f,c in parts]))
handparts,_=base.load_hand();hand=base.render(handparts)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc';large=ImageFont.truetype(font,30);small=ImageFont.truetype(font,22)
page=Image.new('RGB',(1500,600),'white');draw=ImageDraw.Draw(page)
draw.text((25,15),'火龙果：原实例与替代实例（等比例）',font=large,fill='#183241')
for x,img,label in [(250,hand,'XHand'),(750,imgs[0],'原实例 1'),(1250,imgs[1],'替代实例 2')]:
    page.paste(img,(int(x-img.width/2),470-img.height),img);draw.text((x-90,495),label,font=small,fill='#183241')
for x,v in [(750,extents[0]),(1250,extents[1])]:draw.text((x-130,535),' × '.join(f'{z:.1f}' for z in v)+' mm',font=small,fill='#526b78')
out=ROOT/'docs_figs/dataset_44_genesis_repair_v1';out.mkdir(parents=True,exist_ok=True)
page.save(out/'dragonfruit_alternative_equal_scale.png');print(out/'dragonfruit_alternative_equal_scale.png',extents)
