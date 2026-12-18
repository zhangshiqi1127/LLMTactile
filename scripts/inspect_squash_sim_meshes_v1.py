#!/usr/bin/env python3
"""Check the official Squash simulation surfaces against preview scans."""
import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'risk_mvp/assets/expansion_48/squash_v1'


def main():
    preview = {x['id']: x for x in json.loads((DEST/'geometry_report.json').read_text())}
    selected = {x['selected']['id'] for x in json.loads((DEST/'instance_selection.json').read_text())}
    report = []
    for path in sorted((DEST/'official_sim').glob('*/mesh.obj')):
        identifier = path.parent.name
        if identifier not in selected:
            continue
        mesh = trimesh.load(path, force='mesh', process=True)
        extent = mesh.extents * 1000
        prev_extent = np.asarray(preview[identifier]['bbox_mm'])
        rel = np.abs(extent-prev_extent)/prev_extent
        visual = trimesh.load(ROOT/preview[identifier]['decoded_glb'], force='mesh', process=True)
        max_bound_difference_mm = float(np.max(np.abs(mesh.bounds-visual.bounds))*1000)
        volume = float(mesh.volume * 1e6)
        record = {'id': identifier, 'mesh': str(path.relative_to(ROOT)),
                  'bbox_mm': extent.round(3).tolist(), 'volume_cm3': volume,
                  'vertices': int(len(mesh.vertices)), 'faces': int(len(mesh.faces)),
                  'watertight': bool(mesh.is_watertight),
                  'winding_consistent': bool(mesh.is_winding_consistent),
                  'volume_positive': volume > 0,
                  'preview_bbox_max_relative_diff': float(rel.max()),
                  'preview_bounds_max_absolute_diff_mm': max_bound_difference_mm}
        report.append(record)
        print(identifier, 'closed=', mesh.is_watertight, 'bbox_diff=', round(rel.max()*100, 2), '%')
    (DEST/'official_sim_geometry_report.json').write_text(json.dumps(report, indent=2)+'\n')
    assert len(report) == 12, f'Expected 12 meshes, got {len(report)}'
    assert all(x['watertight'] and x['winding_consistent'] and x['volume_positive'] for x in report)
    assert all(x['preview_bbox_max_relative_diff'] < .03 and
               x['preview_bounds_max_absolute_diff_mm'] < 1.0 for x in report)


if __name__ == '__main__':
    main()
