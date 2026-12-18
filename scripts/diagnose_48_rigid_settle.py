#!/usr/bin/env python3
"""Instrument isolated search setup for one-second no-grasp settling."""
import json
import runpy
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_mvp import pregrasp_search
from risk_mvp.scene import cpu

out = Path(sys.argv[sys.argv.index('--out') + 1])

class Done(BaseException):
    pass

def settle(sc, spec, offsets, targets):
    sc.reset()
    p0, r0 = sc.object_pose()
    samples = []
    for step in range(301):
        if step % 5 == 0:
            pos, rot = sc.object_pose()
            c = sc.robot.get_contacts(is_padded=True)
            a, b = cpu(c['link_a']), cpu(c['link_b'])
            valid = cpu(c['valid_mask']).astype(bool)
            contacts = valid & ((a == sc.obj_link) | (b == sc.obj_link))
            samples.append({'step': step, 'position_m': pos.tolist(),
                            'robot_object_contacts': contacts.sum(axis=1).tolist()})
        if step < 300:
            sc.scene.step()
    p1, r1 = sc.object_pose()
    angle = np.degrees(np.arccos(np.clip((np.einsum('eji,ejk->eik', r0, r1).trace(axis1=1, axis2=2)-1)/2, -1, 1)))
    result = {'object': sc.oid, 'duration_s': 1.0, 'sample_hz': 60,
              'initial_position_m': p0.tolist(), 'final_position_m': p1.tolist(),
              'displacement_mm': ((p1-p0)*1000).tolist(), 'rotation_deg': angle.tolist(),
              'finite': bool(np.isfinite(p1).all() and np.isfinite(r1).all()),
              'max_sampled_robot_object_contacts': int(max(max(s['robot_object_contacts']) for s in samples)),
              'samples': samples,
              'limitations': 'Robot contacts sampled at 60 Hz, not every physics step; does not validate collision wall accuracy or physical parameters.'}
    (out/'settle.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'samples'}), flush=True)
    raise Done()

pregrasp_search.run_episode = settle
try:
    runpy.run_module('scripts.search_48_rigid_pose_force', run_name='__main__')
except Done:
    pass
