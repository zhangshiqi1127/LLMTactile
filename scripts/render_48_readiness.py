"""Render a compact overview of the audited 48 objects from the inventory."""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
ft=ImageFont.truetype(FONT,38);fg=ImageFont.truetype(FONT,25)
fn=ImageFont.truetype(FONT,21);fi=ImageFont.truetype(FONT,17)
groups=['局部易损','薄壁与脆弱结构','坚固物体','柔软可压缩']
W=244;H=115; rows=4;left=18;top=150;rowh=160

def main():
    records=json.loads((ROOT/'docs/dataset_48_readiness.json').read_text())['objects']
    image=Image.new('RGB',(left*2+12*W,top+rows*rowh+130),'#f7f9fa');d=ImageDraw.Draw(image)
    d.text((left,18),'48 个物体｜资产检查状态',font=ft,fill='#142a38')
    d.text((left,82),'每类前 4 个为原物体，后 8 个为新增；场景构建不代表碰撞或物理真实性',font=fg,fill='#4b6574')
    for row,group in enumerate(groups):
        items=[r for r in records if r['group']==group];assert len(items)==12
        y=top+row*rowh
        d.text((left,y),group,font=fg,fill='#1e6570')
        for col,r in enumerate(items):
            x=left+col*W;yy=y+38
            d.rounded_rectangle((x+2,yy,x+W-6,yy+H),radius=8,fill='white',outline='#d7e0e5',width=2)
            label=r['name'] if len(r['name'])<=9 else r['name'][:8]+'…'
            d.text((x+12,yy+7),label,font=fn,fill='#172b38')
            d.text((x+12,yy+40),r['id'],font=fi,fill='#71838c')
            passed=r['genesis_rigid_build']=='pass';state='构建通过' if passed else '构建未通过'
            d.text((x+12,yy+72),state,font=fi,fill='#21845c' if passed else '#b25634')
            if r['genesis_fem_build']:
                f=r['genesis_fem_build']=='pass'
                d.text((x+104,yy+72),'FEM 通过' if f else 'FEM 待处理',font=fi,fill='#306cb3' if f else '#b25634')
    y=top+rows*rowh+14
    d.text((left,y),'构建过程包含 Genesis 内部一次预热步进并重置；没有抓取实验。',font=fg,fill='#536c79')
    d.text((left,y+42),'尺寸、质量和损伤阈值来源，以及空心／软体网格限制见对应清单。',font=fg,fill='#536c79')
    out=ROOT/'docs_figs/dataset_48_readiness.png';image.save(out)
    print(out)

if __name__=='__main__':main()
