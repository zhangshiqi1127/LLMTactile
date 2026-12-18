#!/usr/bin/env python3
"""Paired simulated force scan; no physical damage or safety inference."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1'
conditions=[]
for name in ('jelly_pose','jelly_pose_force35'):
    p=out/name;meta=json.loads((p/'geometry_audit.json').read_text());data=np.load(p/'geometry_audit.npz')
    summary=json.loads((p/'summary.json').read_text()) if (p/'summary.json').exists() else None
    forces=data['direct_forces_N']
    sustained=np.minimum(np.minimum(forces[:-2],forces[1:-1]),forces[2:]).max(axis=0)
    rows=[]
    for e,b in enumerate(meta['best']):
        rows.append({'env':e,'offset_m':meta['offsets_m'][e],
                     'sampled_min_volume_ratio':b['ratio'],
                     'sampled_inverted_max':int(data['volume_rows'][data['volume_rows'][:,1]==e,3].max()),
                     'peak_three_sample_distal_force_N':sustained[e].tolist(),
                     'success':summary['runs'][0]['envs'][e]['success'] if summary and 'envs' in summary['runs'][0] else None})
    conditions.append({'name':name,'config':meta,'rows':rows})
a,b=conditions
for k in ('offsets_m','shape','E_Pa','mass_kg','mu','hand_mu','close_speed','press_gain','mindihedral'):
    if a['config'][k]!=b['config'][k]:raise ValueError(f'mismatched factor {k}')
assert a['config']['force_sweep']==[2.5]*3 and b['config']['force_sweep']==[3.5]*3
dest=out/'jelly_pose_force_comparison.json'
dest.write_text(json.dumps({'conditions':conditions,'limitation':'60 Hz sampled; distal total force is not same as one damage region; no real damage model'},indent=2)+'\n')
for c in conditions:
 print(c['name'],json.dumps(c['rows']))
