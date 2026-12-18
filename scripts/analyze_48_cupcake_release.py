#!/usr/bin/env python3
"""Summarize deformation and distal contact signals during grasp/release."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risk_mvp.soft_grasp import rigid_fit

ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);a=ap.parse_args()
data=np.load(a.folder/'geometry_audit.npz');vertices=data['frame_vertices']; ticks=data['frame_ticks']
stages=data['frame_stages']; forces=data['direct_forces_N'][:,0,:]; fstage=data['force_stages']
if not all(stage in stages for stage in ('grasp','lower','open','released')):
    raise ValueError('release trajectory incomplete')
ref=vertices[0]
displacements=[]
for v in vertices:
    R,tr=rigid_fit(ref,v)
    delta=np.linalg.norm(v-(ref@R.T+tr),axis=1)*1000
    displacements.append([np.sqrt(np.mean(delta**2)),np.percentile(delta,95),delta.max()])
displacements=np.asarray(displacements)
idx=lambda name:int(np.flatnonzero(stages==name)[-1])
reported={name:{'tick':int(ticks[idx(name)]),'rms_nonrigid_mm':float(displacements[idx(name),0]),
                'p95_nonrigid_mm':float(displacements[idx(name),1]),'max_node_nonrigid_mm':float(displacements[idx(name),2])}
          for name in ['grasp','lower','open','released']}
result={'reference':'first sampled pre-grasp frame; vertex correspondence, rigid alignment',
        'stage_end':reported,'per_finger_peak_N':forces.max(axis=0).tolist(),
        'per_finger_peak_3samples_N':np.minimum(np.minimum(forces[:-2],forces[1:-1]),forces[2:]).max(axis=0).tolist(),
        'released_contact_max_N':float(forces[fstage=='released'].max()),
        'note':'RMS is over FEM vertices, not physical indentation; force is simulated distal-contact normal impulse per control period; no irreversible damage model'}
def longest_run(mask):
    padded=np.r_[False,mask,False].astype(int)
    change=np.diff(padded)
    starts=np.flatnonzero(change==1);ends=np.flatnonzero(change==-1)
    return int((ends-starts).max()) if len(starts) else 0
grasp=forces[fstage=='grasp']
result['grasp_above_threshold']={str(threshold):{
    finger:{'total_s':float(np.count_nonzero(grasp[:,i]>threshold)/60),
            'longest_contiguous_s':longest_run(grasp[:,i]>threshold)/60}
    for i,finger in enumerate(('thumb','index','middle'))} for threshold in (2,10)}
(a.folder/'release_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
fig,(ax,bx)=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
t=np.arange(1,len(forces)+1)/60
for i,n in enumerate(('thumb','index','middle')):ax.plot(t,forces[:,i],label=n,lw=.8)
ax.set_ylabel('Distal normal force (N)');ax.legend(ncol=3);ax.grid(alpha=.2)
bx.plot(ticks/60,displacements[:,0],marker='.',label='RMS displacement')
bx.plot(ticks/60,displacements[:,1],marker='.',label='95th percentile')
bx.set_ylabel('Non-rigid displacement (mm)');bx.set_xlabel('Time since first control tick (s)')
bx.grid(alpha=.2);bx.legend()
for stage in ('lower','open','released'):
    positions=np.flatnonzero(fstage==stage)
    if len(positions):
        x=(positions[0]+1)/60
        for axis in (ax,bx):axis.axvline(x,color='k',alpha=.4,ls='--')
        ax.text(x,ax.get_ylim()[1]*.96,stage,ha='left',va='top',fontsize=8)
fig.suptitle('Simulated cupcake: force and deformation relative to pre-grasp mesh')
fig.savefig(a.folder/'release_analysis.png',dpi=150)
print(json.dumps(result,indent=2))
