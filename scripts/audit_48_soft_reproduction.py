#!/usr/bin/env python3
"""Compare stored mesh, offsets, phase and force for old soft batch replays."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'


def main():
    records=[json.loads(s) for s in (ROOT/'outputs/risk_mvp/soft_collect_b1/records.jsonl').read_text().splitlines()]
    params=json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']
    rows=[]
    jobs=[('bread_braid',None,None),('bread_sesame_ring',None,None),
          ('bread_sesame_ring',3,2),('bread_cinnamon_roll',None,None)]
    for oid,instance,env in jobs:
        rec=next(x for x in params if x['id']==oid)
        candidates=[r for r in records if r['object']==oid and r['safe_success']]
        if not candidates:candidates=[r for r in records if r['object']==oid and r['held']]
        if instance is not None:candidates=[r for r in candidates if r['instance']==instance and r['env']==env]
        old=min(candidates,key=lambda r:abs(r['mass_g']-rec['mass_g']['value']))
        src=ROOT/'outputs/risk_mvp/soft_collect_b1'/f"inst{old['instance']:04d}"
        stem=oid if instance is None else f'{oid}_inst{instance:04d}_env{env}'
        dst=OUT/'bread_batch_replays'/stem/'legacy'
        if not (dst/'summary.json').exists():continue
        old_mesh=next(src.glob('*.obj'));new_mesh=next(dst.glob('*.obj'))
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        a=np.load(next(src.glob('grasp_E*.npz')));b=np.load(next(dst.glob('grasp_E*.npz')))
        same_offsets=np.array_equal(a['offsets'],b['offsets']);same_phase=np.array_equal(a['phase'],b['phase'])
        old_summary=json.loads((src/'summary.json').read_text())['runs'][0]
        new_summary=json.loads((dst/'summary.json').read_text())['runs'][0]
        info=new_summary['envs'][old['env']]
        item=dict(object=oid,case=stem,instance=old['instance'],env=old['env'],
          old_mesh_sha256=sha(old_mesh),rerun_mesh_sha256=sha(new_mesh),mesh_byte_identical=sha(old_mesh)==sha(new_mesh),
          offsets_exact_equal=bool(same_offsets),phase_sequence_exact_equal=bool(same_phase),
          old_tet_count=old_summary['n_elements'],rerun_tet_count=new_summary['n_elements'],
          old_vertex_count=old_summary['n_vertices'],rerun_vertex_count=new_summary['n_vertices'],
          archived_safe_success=bool(old['safe_success']),archived_held=bool(old['held']),
          rerun_held=bool(info['success']),archived_lift_mm=old['lifted_mm'],rerun_lift_mm=info['lifted_mm'])
        if a['fn'].shape==b['fn'].shape:
            x,y=a['fn'][:,old['env'],:],b['fn'][:,old['env'],:]
            d=np.max(np.abs(x-y),axis=1);hits=np.flatnonzero(d>.1)
            item.update(force_rmse_N=float(np.sqrt(np.mean((x-y)**2))),
                        first_sample_over_0p1N=int(hits[0]) if len(hits) else None,
                        first_time_over_0p1N_s=float(hits[0]/60) if len(hits) else None)
        rows.append(item)
    (OUT/'soft_reproduction_audit.json').write_text(json.dumps(dict(objects=rows,
      caveat='identical surface file/offset/timing do not establish historical simulator version, tetrahedra, internal numerical states, or deterministic contact'),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(rows,ensure_ascii=False))


if __name__=='__main__':main()
