"""Build generated FEM candidates; Genesis internally warms up and resets one step."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_48_meshes import SOFT,OUT
from scripts.audit_48_build import records

def worker(path):
    import genesis as gs
    gs.init(backend=gs.cpu, precision='64', logging_level='warning')
    scene=gs.Scene(fem_options=gs.options.FEMOptions(use_implicit_solver=True),
                   coupler_options=gs.options.SAPCouplerOptions(rigid_floor_contact_type='none',
                                                               rigid_rigid_contact_type='none'),
                   show_viewer=False)
    # Only a numerical placeholder to check construction; no claim about real materials.
    morph=gs.morphs.Mesh(file=path, maxvolume=0.00000005, minratio=1.5, mindihedral=5)
    entity=scene.add_entity(morph, material=gs.materials.FEM.Elastic(E=1e5,nu=.35,rho=300.,model='linear_corotated'))
    print('ADD_OK',flush=True)
    scene.build()
    print('BUILD_OK', 'elements=',entity.n_elements,flush=True)

def main():
    if len(sys.argv)>1:
        worker(sys.argv[1]);return
    env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', TI_NUM_THREADS='2')
    results=[]
    for rec in records():
        rid=rec['id']
        if rid not in SOFT: continue
        path=OUT/'meshes'/rid/'fem_candidate_surface.obj'
        log=OUT/'logs'/f'{rid}_fem.log'
        if not path.exists():
            results.append(dict(id=rid,status='fail',error='candidate surface missing'));continue
        try:
            p=subprocess.run([sys.executable,__file__,str(path)],cwd=ROOT,env=env,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
            output=p.stdout
            status='pass' if p.returncode==0 and 'BUILD_OK' in output else 'fail'
        except subprocess.TimeoutExpired as e:
            output=(e.stdout or b'').decode(errors='replace') if isinstance(e.stdout,bytes) else (e.stdout or '')
            output+='\nTIMEOUT after 180 seconds\n';status='timeout'
        log.write_text(output,errors='replace')
        results.append(dict(id=rid,status=status,log=str(log.relative_to(ROOT)),
                            mode='FEM build with placeholder material; Genesis build performs and resets one warm-up step'))
        print(rid,status,flush=True)
    (OUT/'genesis_fem_builds.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
