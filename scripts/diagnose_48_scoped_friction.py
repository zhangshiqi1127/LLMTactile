#!/usr/bin/env python3
"""Confine robot friction changes to distal links and hold table contact fixed."""
import json
import runpy
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.dataset48_parameter_guard as guard
from risk_mvp.scene import BASE_FRICTION

original = guard.install_post_reset_guard
out = Path(sys.argv[sys.argv.index('--out') + 1])
captured = []

def install(sc, masses, mus):
    audit = original(sc, masses, mus)
    guarded_restore = sc.restore
    contact_reader = sc.finger_contacts
    contact_max = {'other_robot_object_N': 0., 'robot_table_N': 0.}
    def monitored():
        result = contact_reader()
        for key, source in [('other_robot_object_N', 'other_robot_obj_N'),
                            ('robot_table_N', 'table_robot_N')]:
            contact_max[key] = max(contact_max[key], float(np.max(result[source])))
        return result
    sc.finger_contacts = monitored
    def scoped(snapshot):
        guarded_restore(snapshot)
        mu = np.broadcast_to(np.asarray(mus, dtype=float), (sc.E,))
        ratio = np.ones((sc.E, sc.robot.n_links))
        distal = [sc.finger_link[f].idx_local for f in ('thumb', 'index', 'middle')]
        ratio[:, distal] = mu[:, None]/BASE_FRICTION
        sc.robot.set_friction_ratio(ratio, np.arange(sc.robot.n_links))
        # max(object, table) = 1.25 for every sweep value, hence table/object
        # friction stays the same despite changing object surface friction.
        sc.table.set_friction_ratio(np.full((sc.E, sc.table.n_links), 1.25/BASE_FRICTION),
                                    np.arange(sc.table.n_links))
        solver = sc.obj._solver
        def geom_values(link):
            ids = list(range(link.geom_start, link.geom_end))
            ratios = np.asarray(solver.get_geoms_friction_ratio(ids).cpu()).reshape(sc.E, len(ids))
            return ratios * np.asarray(solver.get_geoms_friction(ids).cpu()).reshape(1, len(ids))
        obj = geom_values(sc.obj.base_link)
        table = np.concatenate([geom_values(link) for link in sc.table.links if link.n_geoms], axis=1)
        if not np.allclose(np.maximum(obj[:,:,None], table[:,None,:]), 1.25, atol=1e-5):
            raise RuntimeError('object-table effective friction mismatch')
        non_distal = next(link for link in sc.robot.links if link.n_geoms and link.idx_local not in distal)
        if not np.allclose(geom_values(non_distal), BASE_FRICTION, atol=1e-5):
            raise RuntimeError('non-distal friction mismatch')
        audit['scope'] = {'object_table_effective_mu': 1.25,
                          'non_distal_example_link': non_distal.name,
                          'non_distal_example_mu': BASE_FRICTION,
                          'contact_max_N': contact_max,
                          'note': 'object material also affects contacts with any non-distal robot link; check observed forces'}
    sc.restore = scoped
    captured.append(audit)
    return audit

guard.install_post_reset_guard = install
try:
    runpy.run_module('scripts.search_48_rigid_pose_force', run_name='__main__')
finally:
    if out.exists() and captured:
        (out/'scope_audit.json').write_text(json.dumps(captured, indent=2)+'\n')
