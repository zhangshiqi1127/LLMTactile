#!/usr/bin/env python3
"""Classify new rigid assets for the independent single-convex search."""
import json
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
items=json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']
rows=[]
for o in items:
    if not o['id'].startswith('new_') or o['group']=='柔软可压缩':continue
    folder=ROOT/'risk_mvp/assets/expansion_48/preflight_v1/meshes'/o['id']
    hull=folder/'convex_hull_candidate.obj'; surface=folder/'nonconvex_surface_candidate.obj'
    row={'id':o['id'],'name':o['name'],'group':o['group'],
         'single_convex_candidate':hull.exists(),'nonconvex_surface_candidate':surface.exists()}
    if hull.exists():
        m=trimesh.load(hull,force='mesh',process=False)
        row['bbox_mm']=(m.extents*1000).tolist()
        row['bbox_matches_candidate']=bool(np.allclose(m.extents*1000,o['bbox_mm'],rtol=.01,atol=.1))
        row['positive_hull_volume']=bool(m.convex_hull.volume>0)
    rows.append(row)
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'rigid_asset_coverage.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'checked':len(rows),'single_convex':sum(r['single_convex_candidate'] for r in rows),
                  'nonconvex_only':[r['id'] for r in rows if not r['single_convex_candidate'] and r['nonconvex_surface_candidate']],
                  'no_candidate':[r['id'] for r in rows if not r['single_convex_candidate'] and not r['nonconvex_surface_candidate']],
                  'invalid_single_convex':[r['id'] for r in rows if r['single_convex_candidate'] and not (r['bbox_matches_candidate'] and r['positive_hull_volume'])]},ensure_ascii=False))
