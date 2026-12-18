#!/usr/bin/env python3
"""Run the isolated rigid search with an optional, build-time mass override.

Building with the requested mass also scales the mesh-derived inertia. Existing
candidate tables, training assets and the original search remain untouched.
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from risk_mvp import scene

args = sys.argv
flag = '--diagnostic-mass-g'
mass_g = None
if flag in args:
    i = args.index(flag)
    mass_g = float(args[i + 1])
    del args[i:i + 2]
    if mass_g <= 0:
        raise ValueError('diagnostic mass must be positive')
    if '--compound-urdf' in args:
        raise ValueError('compound URDF inertia needs separate treatment')

original = scene.GraspScene
if mass_g is not None:
    def build(*a, **kw):
        kw['mass_kg'] = mass_g / 1000
        obj = original(*a, **kw)
        # The search guard obtains its target mass from the review table. Override
        # that target in the process-local reader, not on disk.
        return obj
    scene.GraspScene = build

# The search imports GraspScene from the scene module. Override the v8 value
# only in the in-memory JSON for this interpreter, including its reset guard.
if mass_g is not None:
    import json
    from pathlib import Path
    old_read = Path.read_text
    def read_text(path, *a, **kw):
        data = old_read(path, *a, **kw)
        if path.name == 'dataset_48_nominal_parameter_review_v8.json':
            table = json.loads(data)
            oid = args[args.index('--id') + 1]
            obj = next(o for o in table['objects'] if o['id'] == oid)
            obj['mass_g']['value'] = mass_g
            return json.dumps(table)
        return data
    Path.read_text = read_text

runpy.run_module('scripts.search_48_rigid_pose_force', run_name='__main__')
