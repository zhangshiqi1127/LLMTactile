#!/usr/bin/env python3
"""Compare actual simulator contact impulse and joint-projected force readouts."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/risk_mvp/dataset48_factor_isolation_v1'
cases = [('Baseline', ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/cupcake_direct_impulse'),
         ('Baseline repeat', OUT/'cupcake_baseline_repeat'),
         ('Half closing speed', OUT/'cupcake_half_close_speed'),
         ('Half closing speed repeat', OUT/'cupcake_slow_repeat')]
fig, axes = plt.subplots(2,2,figsize=(12,6),sharey=True,layout='constrained')
for ax,(label,path) in zip(axes.flat,cases):
    data = np.load(path/'direct_impulse_diagnostics.npz')
    direct = data['direct_distal_normal_N'][:,0,1]
    projected = data['projected_joint_impulse_N'][:,0,1]
    t=np.arange(len(direct))/60
    ax.plot(t,direct,lw=.9,label='Distal contact impulse / time')
    ax.plot(t,projected,lw=.8,alpha=.7,label='Joint-projected estimate')
    ax.axhline(3.5,color='black',ls='--',lw=.8,label='Index target')
    ax.set_title(label)
    ax.set_xlabel('Time since first force reading (s)')
    ax.set_ylabel('Index force proxy (N)')
    ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8)
fig.suptitle('Cupcake: two simulated force readouts, not physical measurements')
dest=OUT/'cupcake_force_comparison.png'
fig.savefig(dest,dpi=150)
print(dest)
