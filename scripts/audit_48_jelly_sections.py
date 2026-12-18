#!/usr/bin/env python3
"""Visualize original jelly and FEM cross-sections; does not change assets."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1'
base=ROOT/'risk_mvp/assets/expansion_48'
visual=trimesh.load(base/'visual_v1/30/visual.glb',force='scene').to_geometry()
fem=trimesh.load(base/'preflight_v1/meshes/new_30/fem_candidate_surface.obj',force='mesh')
solid_path=OUT/'jelly_solid_candidate/jelly_solid_candidate.obj'
solid=trimesh.load(solid_path,force='mesh') if solid_path.exists() else None
OUT.mkdir(parents=True,exist_ok=True)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
surfaces=[('原始视觉表面',visual),('当前 FEM 表面',fem)]
if solid is not None:surfaces.append(('实心重建候选',solid))
fig,axs=plt.subplots(len(surfaces),3,figsize=(12,4*len(surfaces)))
zs=[.005,.025,.045]
for col,z in enumerate(zs):
    for row,(label,mesh) in enumerate(surfaces):
        ax=axs[row,col]; section=mesh.section(plane_origin=[0,0,z],plane_normal=[0,0,1])
        if section:
            for line in section.discrete: ax.plot(line[:,0]*1000,line[:,1]*1000,linewidth=1.2,color=['#186c91','#d25b33','#358052'][row])
        ax.set(xlim=(-48,48),ylim=(-48,48),aspect='equal',xlabel='x / mm',ylabel='y / mm',title=f'{label} · 高度 {z*1000:g} mm')
        ax.grid(alpha=.15)
fig.suptitle('果冻水平截面：原始外形、空心 FEM 与实心候选',fontsize=16)
fig.tight_layout()
fig.savefig(OUT/'jelly_sections.png',dpi=140)
results=dict(visual_watertight=bool(visual.is_watertight),visual_signed_volume_cm3=float(visual.volume*1e6),
             visual_convex_hull_volume_cm3=float(visual.convex_hull.volume*1e6),
             fem_watertight=bool(fem.is_watertight),fem_volume_cm3=float(fem.volume*1e6),
             solid_candidate_volume_cm3=float(solid.volume*1e6) if solid is not None else None,
             caution='visual is open; visual signed volume and convex-hull volume are not direct physical measurements',
             conclusion='FEM transverse sections have inner boundaries; shell-like candidate, not solid filled jelly',
             section_image='outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_sections.png')
(OUT/'jelly_sections.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(results,ensure_ascii=False))
