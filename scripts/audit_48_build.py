"""Isolated Genesis builds; build internally warms up and resets one step, no grasp."""
from __future__ import annotations
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risk_mvp.multi_data import SPLIT
from risk_mvp.objects import mesh_path

OUT = ROOT / 'risk_mvp/assets/expansion_48/preflight_v1'

def records():
    result = []
    for group, split in SPLIT.items():
        for oid in split['train'] + split['heldout']:
            path = (ROOT/'configs/v1/objaverse_assets'/oid/'textured.obj'
                    if group == 'deformable' else mesh_path(oid))
            result.append(dict(id=oid, group=group, path=str(path), kind='existing'))
    for item in json.loads((ROOT/'docs/dataset_48_selection.json').read_text())['objects']:
        visual_number = Path(item['prepared_visual_path']).parent.name
        result.append(dict(id=f"new_{visual_number}", group=item['category'],
                           name=item['name'], path=str(ROOT/item['prepared_visual_path']), kind='new'))
    assert len(result) == 48
    assert len({r['id'] for r in result}) == 48, 'object identifiers must be unique'
    return result

def check(r):
    logfile = OUT/'logs'/f"{r['id']}.log"
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', TI_NUM_THREADS='2')
    cmd = [str(ROOT/'.venv/bin/python'), str(ROOT/'scripts/check_expansion_48_import.py'), r['path']]
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=120)
        output = p.stdout
        status = 'pass' if p.returncode == 0 and 'BUILD_OK' in output else 'fail'
        exit_code = p.returncode
    except subprocess.TimeoutExpired as e:
        output = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
        output += '\nTIMEOUT after 120 seconds\n'
        status, exit_code = 'timeout', None
    logfile.write_text(output, errors='replace')
    print(r['id'], status, flush=True)
    return dict(**r, status=status, exit_code=exit_code, log=str(logfile.relative_to(ROOT)),
                mode='rigid mesh scene.build; Genesis build performs and resets one warm-up step')

def main():
    (OUT/'logs').mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(check, records()))
    (OUT/'genesis_builds.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
    print('complete', {s:sum(x['status']==s for x in results) for s in ('pass','fail','timeout')}, flush=True)

if __name__ == '__main__':
    main()
