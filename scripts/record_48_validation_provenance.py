#!/usr/bin/env python3
"""Record present inputs/hashes; this cannot prove past runtime provenance."""
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def version(name):
    try:return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:return None


def main():
    items=[ROOT/'docs/dataset_48_nominal_parameter_review_v8.json',
           ROOT/'risk_mvp/scene.py',ROOT/'risk_mvp/episode.py',ROOT/'risk_mvp/collect.py',
           ROOT/'risk_mvp/eval_seq.py',ROOT/'risk_mvp/soft_grasp.py',
           ROOT/'Genesis/genesis/engine/solvers/rigid/collider/contact.py',
           ROOT/'Genesis/genesis/engine/couplers/sap_coupler.py']
    items+=list((ROOT/'scripts').glob('*48*.py'))
    items += [ROOT/'scripts/dataset48_parameter_guard.py']
    objs=json.loads((ROOT/'docs/dataset_48_legacy_grasp_audit.json').read_text())['records']
    for obj in objs:
        if obj['group']=='deformable':continue
        p=ROOT/obj['source'];items += [p,p.with_name(p.stem+'_traces.npz'),ROOT/'outputs/risk_mvp/snapshots'/f"{obj['id']}.json"]
    items += [ROOT/'outputs/risk_mvp/frontend_N/snapshots/012_strawberry.json',
              ROOT/'outputs/risk_mvp/frontend_O/seq/episodes.jsonl',ROOT/'outputs/risk_mvp/soft_collect_b1/records.jsonl']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(items)) if p.exists()}
    def git(*args):
        return subprocess.run(['git',*args],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout.strip()
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],
                           text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout.strip()
    except (FileNotFoundError,subprocess.CalledProcessError):gpu=None
    result=dict(generated_at=datetime.now().astimezone().isoformat(),git_head=git('rev-parse','HEAD'),
        tracked_runtime_diff_stat=git('diff','--stat','--','risk_mvp','configs','Genesis'),
        python=sys.version,platform=platform.platform(),gpu=gpu,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        packages={n:version(n) for n in ('genesis-world','numpy','scipy','trimesh','torch')},
        files_sha256=hashes,
        caveat='Hashes capture workspace at report time, not necessarily the exact software or inputs of historical runs; some pilot scripts evolved between runs.')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'provenance_posthoc.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('wrote',OUT/'provenance_posthoc.json',len(hashes),'files')


if __name__=='__main__':main()
