#!/usr/bin/env python3
"""Generate TetGen candidates; static checks only, not a dynamic/FEM validation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import tetgen
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'risk_mvp/assets/expansion_48/squash_v1'
SWITCHES = 'pq1.5/5a0.00000005Q'


def main():
    report = []
    selection = json.loads((DEST/'instance_selection.json').read_text())
    for item in selection:
        identifier = item['selected']['id']
        src = DEST/'official_sim'/identifier/'mesh.obj'
        mesh = trimesh.load(src, force='mesh', process=True)
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
        v, t, *_ = tetgen.TetGen(np.asarray(mesh.vertices, dtype=np.float64),
                                 np.asarray(mesh.faces, dtype=np.int32)).tetrahedralize(switches=SWITCHES)
        v, t = np.asarray(v), np.asarray(t)
        matrices = np.stack([v[t[:,1]]-v[t[:,0]], v[t[:,2]]-v[t[:,0]], v[t[:,3]]-v[t[:,0]]], axis=1)
        volumes = np.linalg.det(matrices)/6
        ratio = float(volumes.sum()/mesh.volume)
        bbox_error = float(np.max(np.abs(np.ptp(v,axis=0)-mesh.extents))/max(mesh.extents))
        passed = bool(np.isfinite(volumes).all() and (volumes>0).all() and
                      abs(ratio-1)<0.001 and bbox_error<0.001)
        out = DEST/'official_sim'/identifier/'candidate_tets.npz'
        np.savez_compressed(out, vertices_m=v, tetrahedra=t)
        report.append({'id': identifier, 'path': str(out.relative_to(ROOT)),
                       'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
                       'nodes': len(v), 'tetrahedra': len(t),
                       'min_tet_volume_m3': float(volumes.min()),
                       'volume_ratio': ratio, 'relative_extent_error': bbox_error,
                       'positive_tets': bool((volumes>0).all()), 'pass_static_checks': passed})
        print(identifier, 'tets=', len(t), 'static=', passed, flush=True)
    (DEST/'tetrahedralization_report.json').write_text(json.dumps({
        'switches': SWITCHES, 'limitations': 'Static mesh checks only; no dynamics, force or stability validation.',
        'objects': report,
    }, indent=2)+'\n')
    assert len(report)==12 and all(x['pass_static_checks'] for x in report)


if __name__ == '__main__': main()
