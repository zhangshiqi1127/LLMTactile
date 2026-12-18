"""Check tetrahedron orientation and volume against candidate surface, not physical fidelity."""
import json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'risk_mvp/assets/expansion_48/preflight_v1'

def main():
    results=[]
    for path in sorted((OUT/'meshes').glob('*/fem_candidate_tets.npz')):
        data=np.load(path);v=data['vertices_m'];t=data['tetrahedra']
        surface=trimesh.load(path.parent/'fem_candidate_surface.obj',force='mesh')
        vols=np.linalg.det(np.stack([v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]],v[t[:,3]]-v[t[:,0]]],axis=1))/6
        ratio=float(vols.sum()/abs(surface.volume))
        extent_error=float(np.max(np.abs(np.ptp(v,axis=0)-surface.extents))/max(surface.extents))
        valid=bool(np.isfinite(vols).all() and (vols>0).all() and abs(ratio-1)<.001 and extent_error<.001)
        results.append(dict(id=path.parent.name,positive_volumes=bool((vols>0).all()),
                            volume_ratio=ratio,relative_extent_error=extent_error,pass_static_checks=valid))
    assert len(results)==12 and all(r['pass_static_checks'] for r in results),results
    (OUT/'tetrahedra_verification.json').write_text(json.dumps(results,indent=2)+'\n')
    print('12 / 12 tetrahedra sets pass orientation, bounding-box and volume consistency')

if __name__=='__main__':main()
