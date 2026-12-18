#!/usr/bin/env python3
"""Audit a selected refined-jelly environment after every physics step.

Ratios use the initial, before-settling rest mesh as reference. This complements
the existing settled-reference control-tick audit and is process-local only.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import verify_48_soft_contact_pilot
from risk_mvp import soft_grasp

argv=sys.argv[1:]
out=Path(argv[argv.index('--out')+1])
env=int(os.environ.get('DATASET48_SUBSTEP_ENV','2'))
if out.exists() and any(out.iterdir()): raise FileExistsError(out)
orig=soft_grasp.SoftScene.__init__
rows=[]

def volumes(v,el):
    t=v[el]
    return np.einsum('ij,ij->i',np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),t[:,3]-t[:,0])

def init(self,*args,**kwargs):
    orig(self,*args,**kwargs)
    if not 0<=env<self.N: raise ValueError('selected env is out of range')
    rest=volumes(self.rest,self.el)
    if np.any(np.abs(rest)<1e-21): raise ValueError('degenerate initial tet')
    scene_step=self.scene.step
    def capture(*a,**kw):
        result=scene_step(*a,**kw)
        ratio=volumes(self.verts()[env],self.el)/rest
        rows.append({'substep':len(rows),'min_volume_ratio':float(ratio.min()),
                     'inverted':int((ratio<0).sum()),'below_0p1':int((ratio<.1).sum())})
        return result
    self.scene.step=capture

soft_grasp.SoftScene.__init__=init
try:
    import verify_48_soft_refined_tet
finally:
    out.mkdir(parents=True,exist_ok=True)
    (out/'substep_volume_audit.json').write_text(json.dumps({'env':env,'reference':'initial before settling',
        'sampling':'every physics step, including settling and placement; selected env only',
        'rows':rows},indent=2)+'\n')
