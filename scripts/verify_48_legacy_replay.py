#!/usr/bin/env python3
"""Isolated paired replay of one previously successful equal-policy grasp.

The archive contains a snapshot and policy inputs, not a commanded joint
trajectory. Re-execution is therefore not an exact replay. No old config or
archive is changed. The physical trial is independent of the offline virtual
damage judgments, and all four branches use the same old controller/scale.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_mvp.appearance import canonical_partition
from risk_mvp.damage import DamageJudge
from risk_mvp.episode import TrialConfig, run_trial
from risk_mvp.scene import GraspScene
from scripts.dataset48_parameter_guard import install_post_reset_guard


def judgment(force, phase, thresholds):
    judge = DamageJudge(np.asarray(thresholds, float)[None, :])
    for i, f in enumerate(force):
        if phase[i] != 'settle':
            judge.update(f[None, :], i)
    return {'broke': bool(judge.broken[0]), 'event': judge.event[0],
            'hold_steps': 3, 'sampling': '60 Hz controller ticks, after settle'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--id', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', default='gpu', choices=['cpu', 'gpu'])
    a = ap.parse_args()
    audit = json.loads((ROOT/'docs/dataset_48_legacy_grasp_audit.json').read_text())
    src = next(r for r in audit['records'] if r['id'] == a.id)
    if src['group'] == 'deformable':
        raise ValueError('soft FEM objects require their own replay runner')
    record = next(r for r in json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects'] if r['id'] == a.id)
    rows = [json.loads(s) for s in (ROOT/src['source']).read_text().splitlines() if s.strip()]
    good = [r for r in rows if r['success'] and r['policy'] == 'equal']
    if not good:
        raise ValueError(f'no archived successful equal-policy grasp: {a.id}')
    newmass = record['mass_g']['value']/1000
    # Closest historical mass avoids attributing a big change solely to mu;
    # deterministic tie-break is archive order, not experimental outcomes.
    old = min(good, key=lambda r: abs(np.log(r['mass_kg']/newmass)))
    masses = np.array([old['mass_kg'], old['mass_kg'], newmass, newmass])
    mus = np.array([.8, old['mu'], .8, record['friction_mu']['value']])
    labels = ['old_mass_reset_mu_0.8', 'old_mass_recorded_mu',
              'new_mass_mu_0.8', 'new_mass_new_mu']
    snapdir = ROOT/'outputs/risk_mvp/snapshots'
    snap = json.loads((snapdir/f'{a.id}.json').read_text())
    part, _ = canonical_partition(a.id, snapdir)
    sc = GraspScene(a.id, len(labels), backend=a.backend)
    reset_audit = install_post_reset_guard(sc, masses, mus)
    # Historical collection defaults; snapshots or historical software state
    # may have changed, so exact reproduction cannot be assumed.
    cfg = TrialConfig(mu_hat=.5, safety=2., min_safety=1.)
    result = run_trial(sc, snap, part, ['equal']*len(labels),
                       np.full((len(labels), part.k), 1e6), cfg,
                       mass_kg=masses, scale=np.full(len(labels), old['scale']))
    phase = np.asarray(result.log['phase'])
    data = []
    newlo, newhi = record['damage']['scenario_force_N']
    for i, label in enumerate(labels):
        force = result.log['region_F'][:, i, :]
        data.append(dict(condition=label, mass_g=1000*float(masses[i]), mu=float(mus[i]),
                         held=bool(not result.dropped[i]), lifted_mm=1000*float(result.log['lifted_m'][i]),
                         relative_displacement_max_mm=float(result.log['obj_slip_mm'][:,i].max()),
                         region_force_max_N=float(force.max()),
                         allocator_feasible_fraction=float(result.log['alloc_ok'][:,i].mean()),
                         legacy_threshold_judgment=judgment(force, phase, old['thresholds_N']),
                         v8_low_threshold_judgment=judgment(force, phase, [newlo]*part.k),
                         v8_mid_threshold_judgment=judgment(force, phase, [(newlo+newhi)/2]*part.k),
                         v8_high_threshold_judgment=judgment(force, phase, [newhi]*part.k)))
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out/f'{a.id}.json'
    if dest.exists():
        raise FileExistsError(f'refusing to overwrite {dest}')
    out = dict(object=a.id, name=record['name'], historical_source=src['source'],
               selection='successful equal-policy row with mass closest to v8',
               historical_record=old, controller=dict(mu_hat=.5, safety=2., scale=old['scale']),
               v8_damage_interval_N=[newlo, newhi], reset_audit=reset_audit, rows=data,
               limitations=['current snapshot and code may differ from historical run',
                            'policy rerun, not joint-trajectory replay',
                            'same one snapshot and one successful legacy input, not success rate',
                            'friction setting applies to full robot as well as object',
                            'region force may sum fingers, synthetic threshold judgments at 60 Hz',
                            'object-relative displacement is not pure slip'])
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False)+'\n')
    np.savez_compressed(a.out/f'{a.id}_trace.npz', phase=phase, fn=result.log['fn'],
                        region_F=result.log['region_F'], obj_slip_mm=result.log['obj_slip_mm'],
                        has=result.log['has'], target=result.log['target'])
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
