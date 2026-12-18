#!/usr/bin/env python3
"""Instrument a soft pilot with tetrahedron volume-ratio diagnostics.

By default every fifth 60 Hz tick, log det(Ds)/det(Dm) against each run's
reference. DATASET48_AUDIT_EVERY=1 logs every controller tick, not every
physics substep.
Negative values mean orientation inversion relative to that reference; values
near zero indicate nearly collapsed elements. This does not measure real damage.
All normal soft-grasp options are passed through unchanged.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
import verify_48_soft_contact_pilot  # installs the isolated mesh loader
from risk_mvp import soft_grasp

orig = soft_grasp.element_strain
calls = 0
rows = []
sample_every = int(os.environ.get('DATASET48_AUDIT_EVERY', '5'))
if sample_every < 1:
    raise ValueError('DATASET48_AUDIT_EVERY must be positive')
argv = sys.argv[1:]
try:
    out = Path(argv[argv.index('--out')+1])
    start = argv.index('--force-sweep')+1
    end = next((i for i in range(start,len(argv)) if argv[i].startswith('--')),len(argv))
    n_envs = end-start
    if n_envs < 1:
        raise ValueError('at least one force required')
except (ValueError, IndexError) as e:
    raise SystemExit('Pass --out and --force-sweep to this diagnostic') from e


def strain_with_volume_audit(rest, cur, el):
    global calls
    tick, slot = divmod(calls, n_envs+1)
    calls += 1
    result = orig(rest, cur, el)
    if tick % sample_every == 0:
        def signed_vol6(v):
            t = v[el]
            return np.einsum('ij,ij->i', np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]), t[:,3]-t[:,0])
        before, after = signed_vol6(rest), signed_vol6(cur)
        if np.any(np.abs(before) < 1e-21):
            raise ValueError('degenerate reference tet in volume audit')
        ratio = after/before
        bad=np.flatnonzero(ratio<0)
        lo,hi=rest.min(0),rest.max(0)
        centers=rest[el[bad[:10]]].mean(axis=1) if len(bad) else np.zeros((0,3))
        normalized=(centers-lo)/np.maximum(hi-lo,1e-12)
        rows.append(dict(tick=tick, reference='initial_env0' if slot == 0 else f'settled_env{slot-1}',
                         min_volume_ratio=float(ratio.min()),
                         inverted=int(len(bad)), inverted_sample_indices=bad[:10].tolist(),
                         inverted_sample_normalized_centers=normalized.tolist(),
                         below_0p1=int(np.count_nonzero(ratio < .1)),
                         total=int(len(ratio))))
    return result


soft_grasp.element_strain = strain_with_volume_audit
try:
    soft_grasp.main()
finally:
    out.mkdir(parents=True, exist_ok=True)
    (out/'tet_volume_ratio_audit.json').write_text(json.dumps(dict(
        sampling=f'every {sample_every} controller ticks ({60/sample_every:g} Hz); physics substeps and rows between samples not checked',
        sample_every=sample_every,
        negative='inverted relative to initial/settled reference; numerical diagnostic, not material rupture',
        calls=calls, rows=rows), indent=2)+'\n')
