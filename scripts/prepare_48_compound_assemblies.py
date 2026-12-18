#!/usr/bin/env python3
"""Make review-only closed, fixed assemblies from the two USD collision parts.

The box inertia is an explicitly approximate placeholder, not a measured inertial
tensor. Separate collision meshes retain their shared original coordinates.
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1/assemblies'
objects = json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']
for ident in ('new_12', 'new_22'):
    out = OUT/ident
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    info = next(o for o in objects if o['id'] == ident)
    meta = json.loads((ROOT/f'risk_mvp/assets/expansion_48/preflight_v1/meshes/{ident}/usd_collision_parts/metadata.json').read_text())
    meshes = [trimesh.load(ROOT/p['path'], force='mesh', process=False) for p in meta['parts']]
    union = trimesh.util.concatenate(meshes)
    hull = union.convex_hull
    hull.export(out/'assembly_hull.obj')
    box = hull.extents
    mass = info['mass_g']['value']/1000
    inertia = mass/12*np.array([box[1]**2+box[2]**2, box[0]**2+box[2]**2, box[0]**2+box[1]**2])
    robot = ET.Element('robot', name=f'{ident}_fixed_closed')
    link = ET.SubElement(robot, 'link', name='assembly')
    inertial = ET.SubElement(link, 'inertial')
    ET.SubElement(inertial, 'origin', xyz=' '.join(map(str, hull.bounds.mean(axis=0))))
    ET.SubElement(inertial, 'mass', value=str(mass))
    ET.SubElement(inertial, 'inertia', ixx=str(inertia[0]), ixy='0', ixz='0', iyy=str(inertia[1]), iyz='0', izz=str(inertia[2]))
    for part in meta['parts']:
        c = ET.SubElement(link, 'collision')
        ET.SubElement(ET.SubElement(c, 'geometry'), 'mesh', filename=str((ROOT/part['path']).resolve()))
    ET.indent(robot)
    ET.ElementTree(robot).write(out/'assembly.urdf', encoding='unicode', xml_declaration=True)
    manifest = {'id':ident, 'interpretation':'closed lid and body fixed to one rigid link',
                'source_parts':meta['parts'], 'source_warning':meta['note'],
                'bounds_mm':(hull.bounds*1000).tolist(), 'bbox_mm':(box*1000).tolist(),
                'nominal_bbox_mm':info['bbox_mm'], 'mass_kg':mass,
                'inertia_assumption':'uniform bounding box; must not be treated as measured',
                'inertia_diagonal_kg_m2':inertia.tolist()}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    print(ident, 'bbox_mm', np.round(box*1000, 2), 'nominal', info['bbox_mm'])
