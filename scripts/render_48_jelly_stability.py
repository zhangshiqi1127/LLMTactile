#!/usr/bin/env python3
"""Plot sampled jelly FEM orientation and volume stability over time."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'
cases=[('切片填充网格，1/300 s','jelly_inversion'),
       ('平滑网格，1/300 s','jelly_smooth_inversion'),
       ('平滑网格，1/600 s','jelly_smooth_dt600'),
       ('平滑网格，低速控制','jelly_smooth_gentle')]
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True)
for label,name in cases:
    p=OUT/name/'tet_volume_ratio_audit.json'
    if not p.exists():continue
    rows=json.loads(p.read_text())['rows']
    ticks=sorted({r['tick'] for r in rows if r['reference'].startswith('settled_env')})
    groups=[[r for r in rows if r['tick']==t and r['reference'].startswith('settled_env')] for t in ticks]
    t=np.array(ticks)/60
    axs[0].plot(t,[min(x['min_volume_ratio'] for x in g) for g in groups],label=label,lw=1)
    axs[1].plot(t,[max(x['inverted'] for x in g) for g in groups],label=label,lw=1)
axs[0].axhline(0,color='k',lw=.8,ls='--')
axs[0].set_ylabel('最小有向体积比');axs[1].set_ylabel('最多翻转单元数')
axs[1].set_xlabel('控制时间 / 秒（每 5 帧抽样）')
for ax in axs:ax.grid(alpha=.2)
axs[0].legend(fontsize=8);fig.suptitle('果冻 FEM 数值诊断：三个环境中最差值，非真实破裂')
fig.tight_layout();fig.savefig(OUT/'jelly_stability.png',dpi=150)
print('wrote',OUT/'jelly_stability.png')
