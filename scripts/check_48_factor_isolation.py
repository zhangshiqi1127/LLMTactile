#!/usr/bin/env python3
"""Check experiment controls and outputs, not the truth of material parameters."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/risk_mvp/dataset48_factor_isolation_v1'

def read(path):
    return json.loads(path.read_text())

for name in ['settle_apple', 'settle_glass', 'settle_container']:
    d = read(OUT/name/'settle.json')
    assert d['finite'] and d['max_sampled_robot_object_contacts'] == 0, name
for name in ['settle_cupcake', 'settle_jelly']:
    d = read(OUT/name/'settle.json')
    assert d['finite'] and d['max_robot_contacts'] == 0 and d['max_inverted_elements'] == 0, name

for prefix, mass, mus in [('apple', 185, [.5, .8, 1.]), ('glass', 155, [.25, .44, .65])]:
    poses = []
    for mu in mus:
        name = f'{prefix}_grid{round(mu*100):03d}'
        d = read(OUT/name/'summary.json')
        a = d['reset_audit']
        assert np.allclose(a['mass_kg'], mass/1000) and np.allclose(a['requested_mu'], mu), name
        assert np.isclose(a['scope']['object_table_effective_mu'], 1.25), name
        assert all(abs(x) < 1e-8 for x in a['scope']['contact_max_N'].values()), name
        assert all(np.allclose(a['effective_contact_mu_all_geom_pairs'][finger], mu)
                   for finger in ('thumb','index','middle')), name
        poses.append(np.array([row['offset_m'] for row in d['rows']]))
    assert all(np.array_equal(poses[0], p) for p in poses[1:]), prefix
    assert len(np.unique(poses[0], axis=0)) == 9, prefix

for prefix, mass in [('apple', 185), ('glass', 155)]:
    for name in [x for x in OUT.glob(f'{prefix}_mass*/summary.json')]:
        d = read(name)
        assert np.allclose(d['reset_audit']['mass_kg'], d['mass_g']/1000), name
        assert d['mass_g'] != mass, name

probe = read(OUT/'container_probe/probe.json')
assert probe['sample_count'] == len(probe['rows']) == 48
assert probe['matches'] == sum(r['expected_sphere_overlap'] == r['contact_detected'] for r in probe['rows'])
static = read(OUT/'static_compression.json')
assert len(static) == 2 and all(x['status'] == 'pass' and x['relative_residual'] < 1e-7 for x in static)

baseline = read(ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/cupcake_direct_impulse/summary.json')['config']
for name, changed in [('cupcake_half_close_speed', {'close_speed'}),
                      ('cupcake_half_press_gain', {'press_gain'}),
                      ('cupcake_baseline_repeat', set()), ('cupcake_slow_repeat', {'close_speed'})]:
    d = read(OUT/name/'summary.json')
    cfg = d['config']
    diffs = {k for k in baseline if cfg[k] != baseline[k]} - {'out'}
    assert diffs == changed, (name, diffs)
    assert 'envs' in d['runs'][0] and len(d['runs'][0]['envs']) == 1, name
    trace = np.load(OUT/name/'direct_impulse_diagnostics.npz')
    assert len(trace['direct_distal_normal_N']) > 100, name
    assert np.isfinite(trace['direct_distal_normal_N']).all(), name

print('PASS: settling, matched-pose friction controls, mass readbacks, static probe, FEM solves and force trace configuration')
