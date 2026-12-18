#!/usr/bin/env python3
"""Fetch selected public SimSure candidates by byte-range, compile source models."""
import hashlib, io, json, tarfile, time, sys
from pathlib import Path
import pandas as pd, requests, mujoco
R=Path(__file__).resolve().parents[1]; OUT=R/'risk_mvp/assets/expansion_48/simsure_candidates_v4'; OUT.mkdir(parents=True,exist_ok=True)
REV='9a2b7fd82e05dea1db0a3d234f93b76cef29319e'
IDS=[
'physxverse/077ca586c28d41628d2eb637f6fa443c',
'physxverse/0d7cdb8a632a4a099fc1584fbc212463',
'physxverse/a1b5158d11c84e4f858752ebfc9f3400',
'simready/tube_a02',
'objaverse_art/76033605d5634137b7b1d99c60c9f3c7',
'objaverse_art/a8acd0e15eca43959a656716a17577cb',
'objaverse_art/8d186114aca34087be11b43524b6ed9f',
'objaverse_art/aa8c1989fe7040ad841ba37f1bf63a93',
'objaverse_art/88ff8db015ab408d8e467c877b08a2ca',
'physxverse/0291d4c4952f4f4a9abf974106d88933',
]
if len(sys.argv)>1: IDS=sys.argv[1:]
idx=pd.read_parquet('/tmp/tactile_dataset_review/simsure_index.parquet').set_index('id');summary=[]
for id in IDS:
 o=idx.loc[id];start=int(o.offset);end=start+int(o.length)-1
 url=f'https://huggingface.co/datasets/3dailab/SimSure-100K/resolve/{REV}/{o.shard}?candidate={start}'
 error=None
 for attempt in range(3):
  try:
   r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,90));r.raise_for_status();assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'),(r.status_code,r.headers.get('Content-Range'))
   buf=r.content;assert len(buf)==int(o.length)
   with tarfile.open(fileobj=io.BytesIO(buf),mode='r:') as tar:
    for member in tar:
     path=Path(member.name);assert not path.is_absolute() and '..' not in path.parts and (member.isfile() or member.isdir()),member.name
     assert str(path)==id or str(path).startswith(id+'/'),member.name
     tar.extract(member,OUT,filter='data')
   break
  except Exception as ex:
   error=repr(ex);time.sleep(1+attempt)
 else:
  summary.append({'id':id,'error':error});print(id,error,flush=True);continue
 d=OUT/id; model=d/'sim/fixed_main/model.xml';a=d/'asset.json';profile=d/'interaction_profile.json'; row={'id':id,'category':o.category,'license':o.license,'mass_index_kg':o.total_mass_kg,'has_grasps':bool(o.has_grasps),'path':str(model.relative_to(R)),'asset_json':str(a.relative_to(R)),'interaction_profile':str(profile.relative_to(R)),'range_bytes':[start,end],'shard':o.shard,'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'source':f'https://huggingface.co/datasets/3dailab/SimSure-100K/tree/{REV}'}
 try:
  m=mujoco.MjModel.from_xml_path(str(model)); fs=sorted({round(float(m.geom_friction[i,0]),6) for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]});row.update(mujoco_compiled=True,compiled_mass_kg=float(sum(m.body_mass)),sliding_friction=fs,ngeom=m.ngeom,nbody=m.nbody,njnt=m.njnt)
 except Exception as ex:row.update(mujoco_compiled=False,compile_error=repr(ex))
 summary.append(row);print(id,json.dumps(row,ensure_ascii=False),flush=True)
audit_path=OUT/'audit.json'; previous=json.loads(audit_path.read_text())['candidates'] if audit_path.exists() else []; merged={x['id']:x for x in previous};merged.update({x['id']:x for x in summary});audit_path.write_text(json.dumps({'source_revision':REV,'candidates':list(merged.values())},indent=2,ensure_ascii=False)+'\n')
