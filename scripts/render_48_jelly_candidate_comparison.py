#!/usr/bin/env python3
"""Compare cross sections of reconstructed and smooth jelly solid proxies."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'
paths=[ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_solid_candidate/jelly_solid_candidate.obj',
       OUT/'jelly_smooth_candidate_v3/jelly_smooth.obj']
meshes=[trimesh.load(p,force='mesh') for p in paths]
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,z in zip(axs,[.005,.025,.045]):
    for m,label,color in zip(meshes,['切片填充候选','平滑旋转体候选'],['#2577a0','#d37b34']):
        s=m.section(plane_origin=[0,0,z],plane_normal=[0,0,1])
        if s:
            for i,line in enumerate(s.discrete):
                ax.plot(line[:,0]*1000,line[:,1]*1000,color=color,lw=1.4,label=label if i==0 else None)
    ax.set(xlim=(-48,48),ylim=(-48,48),aspect='equal',title=f'距底部 {z*1000:g} mm',xlabel='x / mm',ylabel='y / mm')
    ax.grid(alpha=.15)
axs[0].legend(fontsize=9);fig.suptitle('实心果冻数值候选截面：平滑近似会改变局部外形')
fig.tight_layout();fig.savefig(OUT/'jelly_smooth_sections.png',dpi=140)
print('wrote',OUT/'jelly_smooth_sections.png')
