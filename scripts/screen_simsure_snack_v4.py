#!/usr/bin/env python3
"""Audit a bounded sample of source asset metadata; only retrieve archive ranges."""
import io,json,tarfile,concurrent.futures
import pandas as pd,requests
from pathlib import Path
R=Path(__file__).resolve().parents[1]; rev='9a2b7fd82e05dea1db0a3d234f93b76cef29319e';p=pd.read_parquet('/tmp/tactile_dataset_review/simsure_index.parquet')
q=p[(p.source=='uniphys') & (p.category=='FoodBeverage/Snack') & (p.total_mass_kg<=.15) & (p.length<=3000000)].iloc[::2].head(35)
def check(o):
 x=o._asdict();start=int(x['offset']);end=start+int(x['length'])-1;u=f"https://huggingface.co/datasets/3dailab/SimSure-100K/resolve/{rev}/{x['shard']}?screen={start}";r=requests.get(u,headers={'Range':f'bytes={start}-{end}'},timeout=(15,90));r.raise_for_status();assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/') and len(r.content)==int(x['length'])
 with tarfile.open(fileobj=io.BytesIO(r.content),mode='r:') as f:
  members=[m for m in f if m.name==x['id']+'/asset.json'];assert len(members)==1
  a=json.load(f.extractfile(members[0]));return {'id':x['id'],'name':a['object']['name'],'category':x['category'],'extent_m':a['frame']['extent_m'],'mass_kg':x['total_mass_kg'],'materials':[n['material'] for n in a['parts']],'license':x['license'],'has_grasps':bool(x['has_grasps'])}
out=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 futures={pool.submit(check,o):o.id for o in q.itertuples(index=False)}
 for f in concurrent.futures.as_completed(futures):
  try:out.append(f.result())
  except Exception as e:out.append({'id':futures[f],'error':str(e)})
out.sort(key=lambda x:x['id']);d=R/'docs/dataset_48_simsure_snack_screen_v4.json';d.write_text(json.dumps({'source':f'https://huggingface.co/datasets/3dailab/SimSure-100K/tree/{rev}','selection':'sampled UniPhys snack assets, mass <=0.15kg, size <=3MB','objects':out},ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
