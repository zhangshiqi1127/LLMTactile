#!/usr/bin/env python3
"""Align previous refined-jelly control-tick volume audit to grasp signals."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/jelly_refined_tet'
out=ROOT/'outputs/risk_mvp/dataset48_soft_visual_v1/jelly_prior_onset.json'
audit=json.loads((src/'tet_volume_ratio_audit.json').read_text())['rows']
summary=json.loads((src/'summary.json').read_text())
trace=np.load(src/'grasp_E4e+04.npz')
rows=[]
for e in range(3):
    r=min((x for x in audit if x['reference']==f'settled_env{e}'),key=lambda x:x['min_volume_ratio'])
    t=r['tick']
    rows.append({'env':e,'nominal_index_middle_target_N':summary['config']['force_sweep'][e],
                 'tick':t,'phase':str(trace['phase'][t]),'min_ratio':r['min_volume_ratio'],
                 'inverted':r['inverted'],'ramp_fraction':float(trace['ramp'][t,e]),
                 'projected_force_N':trace['fn'][t,e].tolist(),'has':trace['has'][t,e].tolist()})
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps({'rows':rows,'warning':'volume sampled at 60 Hz; logged projected forces are controller-cycle values, not direct measured real forces; 3 environments share lift-phase timing'},indent=2)+'\n')
print(json.dumps(rows,indent=2))
