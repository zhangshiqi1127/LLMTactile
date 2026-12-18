#!/usr/bin/env python3
"""Plot FEM contact pair impulses versus the joint-projection estimate."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser()
ap.add_argument('folder',type=Path)
a=ap.parse_args()
d=np.load(a.folder/'direct_impulse_diagnostics.npz')
l=np.load(next(a.folder.glob('grasp_E*.npz')))
x=d['projected_joint_impulse_N'][1:,0,1]
y=d['direct_distal_normal_N'][1:,0,1]
if not np.allclose(x,l['fn_imp'][:,0,1]): raise ValueError('unaligned traces')
t=np.arange(len(x))/60
fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
ax.plot(t,x,label='joint impulse projected through one contact')
ax.plot(t,y,label='sum of distal contact-pair normal impulses / time')
ax.axhline(3.5,color='gray',linestyle='--',label='index force target: 3.5 N')
ax.set(xlabel='control time (s)',ylabel='simulated force estimate (N)',title='Cupcake index finger: two simulator readouts')
ax.grid(alpha=.25);ax.legend()
dest=a.folder/'direct_vs_projected_index.png';fig.savefig(dest,dpi=160);print(dest)
