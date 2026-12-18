"""Render review graphics for draft friction and FEM modulus ranges; not validation plots."""
from pathlib import Path
import json
import math
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
f_title=ImageFont.truetype(FONT,36);f_sub=ImageFont.truetype(FONT,22)
f_name=ImageFont.truetype(FONT,20);f_small=ImageFont.truetype(FONT,17)
groups=['局部易损','薄壁与脆弱结构','坚固物体','柔软可压缩']

def main():
    data=json.loads((ROOT/'docs/dataset_48_parameter_candidates_v1.json').read_text())['objects']
    out=ROOT/'docs_figs';out.mkdir(exist_ok=True)
    im=Image.new('RGB',(2600,1900),'white');d=ImageDraw.Draw(im)
    d.text((35,22),'48 个物体｜摩擦候选范围（待审阅）',font=f_title,fill='#172e3b')
    d.text((35,80),'蓝线是待审阅的经验范围；灰色背景为旧刚体仿真采样 0.5–0.9，不是实测的 XHand 摩擦',font=f_sub,fill='#526c78')
    for gi,group in enumerate(groups):
        left=35+(gi%2)*1280; top=135+(gi//2)*850
        d.text((left,top),group,font=f_sub,fill='#1c6072')
        x0=left+265;x1=left+1100;yt=top+62;yb=top+800
        x=lambda v:x0+(x1-x0)*v/1.3
        d.rectangle((x(.5),yt-10,x(.9),yb),fill='#f1f4f4')
        for v in [0,.25,.5,.75,1.,1.25]:
            xx=x(v);d.line((xx,yt-10,xx,yb),fill='#e3e9ec',width=1)
            d.text((xx-13,yt-39),f'{v:g}',font=f_small,fill='#6b818b')
        rr=[r for r in data if r['group']==group];assert len(rr)==12
        for i,r in enumerate(rr):
            y=yt+23+i*59;lo,hi=r['friction_mu']['range']
            d.text((left,y-14),r['name'],font=f_name,fill='#263a48')
            d.line((x(lo),y,x(hi),y),fill='#4c7db1',width=8)
            for xx in [x(lo),x(hi)]:d.ellipse((xx-6,y-6,xx+6,y+6),fill='#4c7db1')
            d.text((x1+10,y-13),f'{lo:g}–{hi:g}',font=f_small,fill='#4c7db1')
    d.text((35,1850),'区间允许重叠；位置不代表已验证的严格排序，具体假设与来源见候选表。',font=f_sub,fill='#536c78')
    im.save(out/'dataset_48_friction_candidates_v1.png')
    soft=[r for r in data if r['group']=='柔软可压缩']
    im=Image.new('RGB',(1900,1050),'white');d=ImageDraw.Draw(im)
    d.text((35,22),'12 个软体｜弹性模量候选范围（待审阅）',font=f_title,fill='#172e3b')
    d.text((35,80),'图示均匀实体 FEM 的初始假设；手感还受形状、填充物和空腔影响',font=f_sub,fill='#526c78')
    x0,x1=360,1650; x=lambda v:x0+(x1-x0)*(math.log10(v)-math.log10(1))/3
    for v in [1,3,10,30,100,300,1000]:
        xx=x(v);d.line((xx,170,xx,925),fill='#e3e9ec',width=2);d.text((xx-10,137),str(v),font=f_small,fill='#6b818b')
    for i,r in enumerate(soft):
        y=195+i*60;lo,hi=r['stiffness']['young_modulus_kPa_range']
        d.text((35,y-13),r['name'],font=f_name,fill='#263a48')
        col='#bd8150' if r['id']=='new_29' else '#8065aa'
        d.line((x(lo),y,x(hi),y),fill=col,width=8)
        for xx in [x(lo),x(hi)]:d.ellipse((xx-6,y-6,xx+6,y+6),fill=col)
        d.text((x1+15,y-12),f'{lo:g}–{hi:g}',font=f_small,fill=col)
    d.text((35,960),'单位 kPa，对数尺度；橡胶鸭的空腔未建模，不能把实体占位 E 当壳体材料。',font=f_sub,fill='#536c78')
    im.save(out/'dataset_48_softness_candidates_v1.png')
    print('saved two candidate-range graphics')

if __name__=='__main__':main()
