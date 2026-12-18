#!/usr/bin/env python3
"""Make current offline selection after bounded Genesis repair experiments."""
import copy
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'docs/dataset_44_genesis_adapted_v1.json'
OUT=ROOT/'risk_mvp/assets/dataset_43_genesis_repaired_v1'
data=copy.deepcopy(json.loads(BASE.read_text()))
specs={
 '012_strawberry':{
   'source':'outputs/risk_mvp/dataset44_revolved_soft_proxy_v1/012_strawberry',
   'tests':['outputs/risk_mvp/dataset44_revolved_soft_proxy_v1/012_strawberry/result.json',
            'outputs/risk_mvp/dataset44_revolved_soft_proxy_v1_repeat/012_strawberry/result.json',
            'outputs/risk_mvp/dataset44_revolved_soft_proxy_v1_press/012_strawberry/result.json'],
   'note':'平滑横截面软体代理；原始视觉保持不变。局部碰撞轮廓近似误差较大，须检查手指接触。'},
 'new_06':{
   'source':'outputs/risk_mvp/dataset44_polar_soft_proxy_v1/new_06',
   'tests':['outputs/risk_mvp/dataset44_polar_soft_proxy_v1/new_06/result.json',
            'outputs/risk_mvp/dataset44_polar_soft_proxy_v1_repeat/new_06/result.json',
            'outputs/risk_mvp/dataset44_polar_soft_proxy_v1_press/new_06/result.json'],
   'note':'按原表面横截面生成并平滑的软体代理；原始视觉和材料参数不变。'},
}
for oid,spec in specs.items():
    o=next(x for x in data['objects'] if x['id']==oid)
    tests=[]
    for path in spec['tests']:
        record=json.loads((ROOT/path).read_text())
        assert record['id']==oid and record['status']=='pass'
        assert record['max_inverted']==0 and record['max_near_collapse']==0
        assert record['duration_s']==1 and len(record['samples'])==201
        tests.append({'path':path,'min_volume_ratio':record['min_volume_ratio'],
                      'max_floor_penetration_mm':max(0,-1000*record['min_z_m'])})
    dest=OUT/oid;dest.mkdir(parents=True,exist_ok=True)
    for fname in ['proxy_surface.obj','proxy_tets.npz','geometry_audit.json']:
        shutil.copy2(ROOT/spec['source']/fname,dest/fname)
    surface=(dest/'proxy_surface.obj').relative_to(ROOT).as_posix()
    tets=(dest/'proxy_tets.npz').relative_to(ROOT).as_posix()
    audit=json.loads((dest/'geometry_audit.json').read_text())
    g=o['geometry_source_record']
    o['previous_simulation_geometry']={'surface_obj':g.get('surface_obj'),'tetrahedral_candidate_path':o['tetrahedral_candidate_path']}
    g.update(surface_obj=surface,tetrahedra_npz=tets,
             tetrahedra_sha256=hashlib.sha256((dest/'proxy_tets.npz').read_bytes()).hexdigest(),
             simulation_bbox_mm=audit['proxy_bbox_mm'],status='repaired_proxy_passed_drop_repeat_and_small_displacement',
             adaptation_note=spec['note'])
    o['asset_paths']['surface_obj']=surface;o['asset_paths']['tetrahedra_npz']=tets;o['tetrahedral_candidate_path']=tets
    o['selected_adaptation']={'selection':'用户要求解决原网格异常；数值与原资产来源保持不变',
        'description':spec['note'],'tests':tests,'geometry_audit':(dest/'geometry_audit.json').relative_to(ROOT).as_posix(),
        'warning':'仅两次 1 s 落地和一次 1 mm 约束加载；未验证 XHand 接触、损伤或真实物理。'}
    copied_test=ROOT/f'outputs/risk_mvp/dataset43_genesis_repaired_v1_final/{oid}/result.json'
    if copied_test.exists():
        result=json.loads(copied_test.read_text())
        o['selected_adaptation']['copied_asset_test']={'path':copied_test.relative_to(ROOT).as_posix(),
            'status':result['status'],'min_volume_ratio':result.get('min_volume_ratio')}
    data['selected_adaptation_ids'].append(oid)

dragon=next(x for x in data['objects'] if x['id']=='ext_006_dragonfruit')
data['objects']=[x for x in data['objects'] if x['id']!='ext_006_dragonfruit']
data['excluded_unresolved']=[{'id':dragon['id'],'name':dragon['name'],
    'reason':'较贴合的原实例与同类替代网格在落地或加载复测发生翻转；通过的平滑候选表面突起被明显弱化，尚不适合直接替代该类别的接触形状。按用户要求暂从当前可用清单移除。',
    'full_previous_record':dragon,'backup':'risk_mvp/assets/dataset_44_snapshot_v1/manifest.json',
    'candidate_diagnostics':'outputs/risk_mvp/dataset44_dragonfruit2_revolved_v1/'}]
data['version']='dataset_43_genesis_repaired_v1'
data['status']='43 个离线候选；保留用户选定六项，修复草莓和番茄，火龙果暂移出；未接入训练。'
data['baseline_manifest']='docs/dataset_44_genesis_adapted_v1.json'
data['object_count']=len(data['objects'])
data['deformable_count']=sum(o['representation']=='deformable_candidate' for o in data['objects'])
assert data['object_count']==43 and len(data['selected_adaptation_ids'])==8
data['repair_files']=[]
for p in sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'):
    data['repair_files'].append({'path':p.relative_to(ROOT).as_posix(),'size_bytes':p.stat().st_size,
                                 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
(ROOT/'docs/dataset_43_genesis_repaired_v1.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print('Saved 43-object independent offline selection; strawberry and tomato proxies; dragonfruit excluded with backup.')
