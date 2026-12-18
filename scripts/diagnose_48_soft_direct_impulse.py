#!/usr/bin/env python3
"""Compare projected joint impulse with summed distal-link SAP normal impulses.

This is an isolated simulator diagnostic, not a calibrated real force sensor.
All five physics substeps of each control tick are included.
"""
import os
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import verify_48_soft_contact_pilot
from risk_mvp import soft_grasp

argv=sys.argv[1:]
out=Path(argv[argv.index('--out')+1])
if out.exists() and any(out.iterdir()): raise FileExistsError(out)
init_orig=soft_grasp.SoftScene.__init__
step_orig=soft_grasp.SoftScene.step
contacts_orig=soft_grasp.SoftScene.finger_contacts
records=[]

def init(self,*args,**kwargs):
    init_orig(self,*args,**kwargs)
    scene_step=self.scene.step
    def capture(*a,**kw):
        result=scene_step(*a,**kw)
        h=self.scene.sim.coupler.rigid_fem_contact
        n=int(h.n_contact_pairs[None])
        if n:
            p=h.contact_pairs
            links=p.link_idx.to_numpy()[:n]
            envs=p.batch_idx.to_numpy()[:n] if self.batched else np.zeros(n,int)
            gamma=p.sap_info.gamma.to_numpy()[:n]
            for i,f in enumerate(soft_grasp.FINGERS):
                selected=links==self.links[f].idx
                np.add.at(self._direct_impulse[:,i],envs[selected],gamma[selected,2])
        return result
    self.scene.step=capture

def step(self,target):
    self._direct_impulse=np.zeros((self.N,3))
    result=step_orig(self,target)
    self._direct_force=self._direct_impulse/(self.n_ctrl*self.a.dt)
    return result

def contacts(self,tau,vimp,J=None):
    result=contacts_orig(self,tau,vimp,J)
    records.append({'direct_distal_normal_N':self._direct_force.copy(),
                    'projected_joint_impulse_N':np.stack([result[f]['fn_imp'] for f in soft_grasp.FINGERS],axis=1),
                    'contact_pairs':self.pair_n.copy()})
    if os.environ.get('DATASET48_USE_DIRECT') == '1':
        for i,f in enumerate(soft_grasp.FINGERS):
            result[f]['fn']=np.maximum(self._direct_force[:,i],0.)
    return result

soft_grasp.SoftScene.__init__=init
soft_grasp.SoftScene.step=step
soft_grasp.SoftScene.finger_contacts=contacts
try:
    soft_grasp.main()
finally:
    out.mkdir(parents=True,exist_ok=True)
    (out/'direct_impulse_metadata.json').write_text(json.dumps({
        'controller_uses_direct_contact_impulses':os.environ.get('DATASET48_USE_DIRECT') == '1',
        'units':'normal impulses summed by distal finger over the control interval, divided by interval duration',
        'warning':'simulator internal quantity; not a real sensor measurement'},indent=2)+'\n')
    if records:
        np.savez_compressed(out/'direct_impulse_diagnostics.npz',
                            **{k:np.stack([r[k] for r in records]) for k in records[0]})
