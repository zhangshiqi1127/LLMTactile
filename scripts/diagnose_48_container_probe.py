#!/usr/bin/env python3
"""Sphere contact probe against two fixed source collision meshes, no robot.

This checks a few known-inside/near/outside positions, not grasp dynamics or
thin-wall deformation. Keep source collision geometry and transforms intact.
"""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import genesis as gs

out = ROOT/'outputs/risk_mvp/dataset48_factor_isolation_v1/container_probe'
if out.exists() and any(out.iterdir()):
    raise FileExistsError(out)
out.mkdir(parents=True, exist_ok=True)
base = ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes/new_12/usd_collision_parts'
paths = [base/'part_1.obj', base/'part_2.obj']
meshes = [trimesh.load(p, force='mesh', process=True) for p in paths]
if not all(m.is_watertight for m in meshes):
    raise ValueError('source occupancy needs watertight meshes')
gs.init(backend=gs.cpu, precision='32', logging_level='warning')
scene = gs.Scene(sim_options=gs.options.SimOptions(dt=1/300, gravity=(0,0,0)), show_viewer=False)
for path in paths:
    scene.add_entity(gs.morphs.Mesh(file=str(path), fixed=True, convexify=False,
                                   decimate=False, watertighten=0,
                                   decompose_object_error_threshold=0.))
probe = scene.add_entity(gs.morphs.Sphere(radius=.003, pos=(1,1,1)),
                         material=gs.materials.Rigid(rho=1000))
scene.build()
rng = np.random.default_rng(48)
results = []
for mi, mesh in enumerate(meshes):
    # Choose large triangles, avoiding slivers and recording exact points.
    candidates = np.flatnonzero(mesh.area_faces > np.percentile(mesh.area_faces, 80))
    faces = rng.choice(candidates, size=min(8, len(candidates)), replace=False)
    for face in faces:
        center = mesh.triangles_center[face]
        normal = mesh.face_normals[face]
        for delta in (-.002, .002, .008):
            p = center + normal*delta
            distances = [float(trimesh.proximity.closest_point(m, p[None])[1][0]) for m in meshes]
            inside = any(bool(m.contains(p[None])[0]) for m in meshes)
            expected = inside or min(distances) < .003
            probe.set_pos(p, zero_velocity=True)
            scene.step()
            contact = probe.get_contacts(is_padded=True)
            valid = np.asarray(contact['valid_mask'].cpu(), dtype=bool)
            forces = np.asarray(contact['force_a'].cpu())
            found = bool(valid.any())
            results.append({'part': mi+1, 'triangle': int(face), 'delta_m': delta,
                            'sphere_center_m': p.tolist(), 'nearest_source_distance_m': min(distances),
                            'inside_source': inside, 'expected_sphere_overlap': expected,
                            'contact_detected': found, 'contact_count': int(valid.sum()),
                            'max_contact_force_N': float(np.linalg.norm(forces[valid], axis=-1).max()) if found else 0.})
data = {'probe_radius_m': .003, 'gravity': 0, 'sample_count': len(results),
        'matches': sum(x['expected_sphere_overlap'] == x['contact_detected'] for x in results),
        'rows': results,
        'limitations': 'fixed meshes and teleported rigid sphere, finite sample; source-mesh proximity is not physical ground truth; dynamic moving-assembly contact and thin-wall deformation are not tested'}
(out/'probe.json').write_text(json.dumps(data, indent=2)+'\n')
print('matches', data['matches'], '/', data['sample_count'], flush=True)
