#!/usr/bin/env python3
"""Compare archived normal-force traces with two isolated re-executions.

One old successful sample per object; not proof of historic runtime friction.
Old traces were saved at 30 Hz and float16; compare matching sampled ticks.
"""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'


def main():
    rows=[]
    for p in sorted((OUT/'archived_force').glob('*.json')):
        d=json.loads(p.read_text()); old=d['historical_record']; z=np.load(ROOT/d['trace_source'])
        a=np.asarray(z['fn'][old['trace_index']],float)
        replay=np.load(p.with_name(p.stem+'_trace.npz'));f=np.asarray(replay['fn'][::2],float)
        if f.shape != (len(a),4,3):raise ValueError(f'trace shape mismatch: {p}')
        matches=[]
        for idx in range(2):
            delta=f[:,idx,:]-a
            matches.append(dict(condition=d['rows'][idx]['condition'],
              rmse_N=float(np.sqrt(np.mean(delta**2))),mae_N=float(np.mean(np.abs(delta))),
              abs_lift_error_mm=abs(d['rows'][idx]['lifted_mm']-old['lifted_mm']),
              held_match=d['rows'][idx]['held']==old['success']))
        rows.append(dict(object=d['object'],name=d['name'],recorded_mu=old['mu'],matches=matches))
    (OUT/'legacy_trace_match.json').write_text(json.dumps(dict(objects=rows,
      caveat='one selected successful equal-policy example per object; 30Hz quantized force traces; '
             'same controller and current snapshot, and current historical provenance cannot be proven'),
      ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(rows,ensure_ascii=False))


if __name__=='__main__':main()
