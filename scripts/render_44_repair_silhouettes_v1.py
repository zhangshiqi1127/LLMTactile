#!/usr/bin/env python3
"""Plot original and selected physical proxy cross-sections at equal scale."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
SNAP=ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
objects={o['id']:o for o in json.loads((SNAP/'manifest.json').read_text())['objects']}
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc')
choices=[('草莓','012_strawberry','outputs/risk_mvp/dataset44_revolved_soft_proxy_v1/012_strawberry/proxy_surface.obj'),
         ('番茄','new_06','outputs/risk_mvp/dataset44_polar_soft_proxy_v1/new_06/proxy_surface.obj')]
fig,axes=plt.subplots(len(choices),3,figsize=(11,7),layout='constrained')
for i,(name,oid,path) in enumerate(choices):
    original=trimesh.load(SNAP/objects[oid]['geometry_source_record']['surface_obj'],force='mesh',process=True)
    proxy=trimesh.load(ROOT/path,force='mesh',process=True)
    lo,hi=original.bounds
    for j,fraction in enumerate((.25,.5,.75)):
        ax=axes[i,j];z=lo[2]+fraction*(hi[2]-lo[2])
        for mesh,color,label in [(original,'#18866a','原物理表面'),(proxy,'#e38336','新碰撞/软体表面')]:
            cut=mesh.section(plane_origin=[0,0,z],plane_normal=[0,0,1])
            if cut:
                for k,poly in enumerate(cut.discrete):
                    ax.plot(poly[:,0]*1000,poly[:,1]*1000,color=color,lw=1.4,label=label if k==0 else None)
        ax.set_aspect('equal');ax.grid(alpha=.18);ax.set_title(f'{name} · 高度 {fraction:.0%}',fontproperties=font,fontsize=10)
        if j==0:ax.set_ylabel('mm')
        ax.set_xlabel('mm')
fig.suptitle('原物理表面与候选网格：相同高度的截面比较',fontproperties=font,fontsize=14)
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,prop=font,loc='outside lower center',ncol=2)
out=ROOT/'docs_figs/dataset_44_genesis_repair_v1';out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'strawberry_tomato_cross_sections.png',dpi=170);print(out/'strawberry_tomato_cross_sections.png')
