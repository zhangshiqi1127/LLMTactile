#!/usr/bin/env python3
"""Plot matched 3x3 grasp-position sensitivity across friction settings."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/risk_mvp/dataset48_factor_isolation_v1'
fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout='constrained')
for row, (prefix, name, levels) in enumerate([
        ('apple','Apple: 185 g, index/middle target 2.5 N',[.5,.8,1.]),
        ('glass','Glass: 155 g, index/middle target 1.5 N',[.25,.44,.65])]):
    for col, mu in enumerate(levels):
        d = json.loads((OUT/f'{prefix}_grid{round(mu*100):03d}'/'summary.json').read_text())
        values = np.zeros((3,3))
        for item in d['rows']:
            i, j = divmod(item['env'], 3)
            values[j,i] = item['drift_mm']
        ax = axes[row,col]
        ax.imshow(np.clip(values, 0, 10), origin='lower', cmap='YlOrRd', vmin=0, vmax=10)
        for item in d['rows']:
            i,j = divmod(item['env'], 3)
            label = f"{item['drift_mm']:.1f}" if item['lift_m'] > .035 else 'low lift'
            symbol = '' if item['success'] else ' ×'
            ax.text(i,j,label+symbol,ha='center',va='center',fontsize=10,
                    color='white' if values[j,i] >= 6 else 'black')
        ax.set_xticks([0,1,2], ['-1','0','+1'])
        ax.set_yticks([0,1,2], ['-1','0','+1'])
        ax.set_xlabel('X offset from center (mm)')
        ax.set_ylabel('Z offset (mm)')
        ax.set_title(f'{name}\nEffective finger friction = {mu:g}', fontsize=10)
fig.colorbar(ScalarMappable(norm=Normalize(0,10),cmap='YlOrRd'), ax=axes,
             label='Hold drift (mm), color clipped at 10', shrink=.8)
fig.suptitle('Matched positions; × means grasp criterion failed', fontsize=13)
dest=OUT/'matched_pose_friction.png'
fig.savefig(dest,dpi=160)
print(dest)
