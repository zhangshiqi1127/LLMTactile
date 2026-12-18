#!/usr/bin/env python3
"""Visualize logged force-estimator quantities for a single environment."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser()
ap.add_argument('folder',type=Path)
ap.add_argument('--env',type=int,default=0)
ap.add_argument('--finger',choices=('thumb','index','middle'),default='index')
a=ap.parse_args()
raw=np.load(a.folder/'force_estimator_diagnostics.npz')
tracefile=next(a.folder.glob('grasp_E*.npz'))
log=np.load(tracefile)
i=('thumb','index','middle').index(a.finger)
imp,servo,pairs,g=(raw[k][1:,a.env,i] for k in ('fn_imp','fn_servo','pairs','g'))
if not np.allclose(imp,log['fn_imp'][:,a.env,i]): raise ValueError('force traces do not align')
T=len(imp); t=np.arange(T)/60; phase=log['phase']; fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,constrained_layout=True)
axes[0].plot(t,imp,label='impulse/Jacobian estimate')
axes[0].plot(t,servo,label='servo projection, clipped',alpha=.8)
axes[0].set_ylabel('force estimate (N)');axes[0].legend()
axes[1].plot(t,pairs);axes[1].set_ylabel('contact pairs / tick')
axes[2].plot(t,np.linalg.norm(g,axis=1));axes[2].set_ylabel('Jacobian norm (m)');axes[2].set_xlabel('control time (s)')
for ax in axes:
    for phase_name,color in [('lift','#eef6fa'),('hold','#f5f1e8')]:
        q=np.flatnonzero(phase==phase_name)
        if len(q): ax.axvspan(q[0]/60,q[-1]/60,color=color,zorder=-1)
    ax.grid(alpha=.25)
fig.suptitle(f'FEM force diagnostics: {a.finger}, env {a.env} (not measured force)')
dest=a.folder/f'force_diagnostic_env{a.env}_{a.finger}.png';fig.savefig(dest,dpi=160);print(dest)
