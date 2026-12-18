#!/usr/bin/env python3
"""Offline synthetic threshold checks on saved soft grasp force traces.

Each finger is treated as a separate contact region: this is a proxy, not
actual contact-region attribution or measured damage. Three consecutive 60 Hz
controller samples match the project-style rule, not three physics substeps.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'
PARAMS = ROOT/'docs/dataset_48_nominal_parameter_review_v8.json'


def analyse(path, ident):
    summary = json.loads((path/'summary.json').read_text())
    obj = next(x for x in json.loads(PARAMS.read_text())['objects'] if x['id'] == ident)
    low, high = obj['damage']['scenario_force_N']
    traces = sorted(path.glob('grasp_E*.npz'))
    if len(traces) != 1:
        raise ValueError(f'expected one force trace at {path}, got {traces}')
    data = np.load(traces[0]); fn = np.asarray(data['fn'], float); phase = data['phase']
    results = []
    for e in summary['runs'][0]['envs']:
        force = fn[:, e['env'], :]
        sustained = np.minimum.reduce((force[:-2], force[1:-1], force[2:]))
        def flag(threshold):
            hits = np.argwhere(sustained > threshold)
            if not len(hits):
                return {'crossed': False}
            t, finger = hits[0]; t = int(t+2)
            return {'crossed': True, 'step_60hz': t, 'phase': str(phase[t]),
                    'finger': ('thumb','index','middle')[int(finger)],
                    'sustained_N': float(sustained[t-2, finger])}
        results.append(dict(env=e['env'], force_target_N=e['force_N'], held=e['success'],
            lifted_mm=e['lifted_mm'], max_force_N=force.max(axis=0).tolist(),
            max_sustained_N=sustained.max(axis=0).tolist(),
            low=flag(low), midpoint=flag((low+high)/2), high=flag(high),
            strain_peak=e['strain_peak'], strain_hold=e['strain_hold']))
    return dict(object=ident, source=str(path.relative_to(ROOT)), damage_interval_N=[low, high],
        method='finger force proxy, 3 consecutive 60 Hz controller samples, includes close',
        limitations=['actual contact-region sums may differ', 'force is impulse-based estimate',
                     'thresholds are synthetic, not material fracture measurements'], envs=results)


def main():
    paths = [(ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1/cupcake_pose2','new_27'),
             (OUT/'cupcake_fixed_hand','new_27'),
             (OUT/'jelly_solid','new_30'),
             (OUT/'kaiser_legacy_replay/v8_parameters_old_mesh','bread_kaiser'),
             (OUT/'jelly_inversion','new_30'),
             (OUT/'jelly_smooth_inversion','new_30'),
             (OUT/'jelly_smooth_dt600','new_30'),
             (OUT/'jelly_smooth_gentle','new_30')]
    for oid in ('bread_braid','bread_sesame_ring','bread_cinnamon_roll'):
        paths.extend([(OUT/'bread_replays'/oid/'v8_parameters_old_mesh',oid),
                      (OUT/'bread_replays'/oid/'v8_parameters_candidate_mesh',oid),
                      (OUT/'bread_batch_replays'/oid/'v8_parameters_old_mesh',oid)])
        paths.extend((p/'v8_parameters_old_mesh',oid) for p in (OUT/'bread_batch_replays').glob(f'{oid}_inst*'))
    records = [analyse(p, oid) for p, oid in paths if (p/'summary.json').exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'soft_damage_trace_audit.json').write_text(json.dumps(records, indent=2)+'\n')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
