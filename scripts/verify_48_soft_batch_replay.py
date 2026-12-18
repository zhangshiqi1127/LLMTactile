#!/usr/bin/env python3
"""Replay the full archived 12-environment soft batch before changing params.

All offsets, force targets and shared phase timing use the original settings.
The original per-tick joint commands are not stored, so this is re-execution.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def valid_json(value):
    if isinstance(value,float) and not math.isfinite(value):
        return '+Infinity' if value>0 else '-Infinity' if value<0 else 'NaN'
    if isinstance(value,dict):return {k:valid_json(v) for k,v in value.items()}
    if isinstance(value,list):return [valid_json(v) for v in value]
    return value


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--id',required=True,choices=['bread_braid','bread_kaiser','bread_sesame_ring','bread_cinnamon_roll'])
    ap.add_argument('--instance',type=int);ap.add_argument('--env',type=int)
    ap.add_argument('--out-root',type=Path,default=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays')
    a=ap.parse_args()
    if (a.instance is None)!=(a.env is None):raise ValueError('specify both --instance and --env')
    stem=a.id if a.instance is None else f'{a.id}_inst{a.instance:04d}_env{a.env}'
    dest=a.out_root/stem
    if dest.exists():raise FileExistsError(dest)
    obj=next(x for x in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if x['id']==a.id)
    rows=[json.loads(s) for s in (ROOT/'outputs/risk_mvp/soft_collect_b1/records.jsonl').read_text().splitlines()]
    good=[r for r in rows if r['object']==a.id and r['safe_success']]
    selection='archived held-and-force-safe sample'
    if not good:
        good=[r for r in rows if r['object']==a.id and r['held']]
        selection='archived held sample; old virtual force threshold triggered'
    if a.instance is not None:good=[r for r in good if r['instance']==a.instance and r['env']==a.env]
    if not good:raise ValueError('no matching archived held sample')
    old=min(good,key=lambda r:abs(r['mass_g']-obj['mass_g']['value']))
    path=ROOT/'outputs/risk_mvp/soft_collect_b1'/f"inst{old['instance']:04d}"/'summary.json'
    cfg=json.loads(path.read_text())['config']
    common=[sys.executable,str(ROOT/'scripts/verify_48_soft_contact_pilot.py'),
        '--shape',cfg['shape'],'--nu',str(cfg['nu']),'--force-sweep',*map(str,cfg['force_sweep']),
        '--jitter-mm',str(cfg['jitter_mm']),'--seed',str(cfg['seed']),
        '--offset',*map(str,cfg['offset']),'--no-render','--backend','gpu']
    cases=[('legacy',['--E',str(cfg['E'][0]),'--rho',str(cfg['rho']),
                      '--mu',str(cfg['mu']),'--hand-mu',str(cfg['hand_mu'])]),
           ('v8_parameters_old_mesh',['--E',str(1000*obj['softness']['young_modulus_kPa']),
                      '--mass-kg',str(obj['mass_g']['value']/1000),
                      '--mu',str(obj['friction_mu']['value']),'--hand-mu',str(obj['friction_mu']['value'])])]
    dest.mkdir(parents=True);results=[]
    for label,params in cases:
        d=dest/label
        with (dest/f'{label}.log').open('w') as log:
            p=subprocess.run(common+params+['--out',str(d)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        item=dict(case=label,returncode=p.returncode)
        if (d/'summary.json').exists():item['result']=json.loads((d/'summary.json').read_text())['runs'][0]
        results.append(item);(dest/'progress.json').write_text(json.dumps(results,indent=2)+'\n')
        if p.returncode or 'result' not in item or 'error' in item['result']:raise RuntimeError(f'{label} failed')
    (dest/'comparison.json').write_text(json.dumps(valid_json(dict(object=a.id,historical_record=old,selection=selection,
       original_summary=str(path.relative_to(ROOT)),cases=results,
       limitations=['one old instance/batch', 'current code and runtime may differ from historical',
        'v8 parameters applied to old mesh, not candidate FEM mesh',
        'old nu reused; synthetic thresholds are not real damage'])),allow_nan=False,indent=2)+'\n')
    print('WROTE',dest/'comparison.json',flush=True)


if __name__=='__main__':main()
