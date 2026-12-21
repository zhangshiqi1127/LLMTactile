#!/usr/bin/env python3
"""Build an isolated 51-object dataset manifest from the phone asset bundle.

Never changes existing runtime configs or the original 43-object snapshot.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'outputs/phone_assets_v1'
DEST = ROOT/'risk_mvp/assets/phone_capture_dataset_v1'
BASE = ROOT/'docs/dataset_43_genesis_repaired_v1.json'
LOG = ROOT/'outputs/risk_mvp/dataset51_phone_integration_v1'

REPLACE = {'apple': ('new_02', '苹果'), 'banana': ('new_01', '香蕉'),
           'orange': ('new_03', '橘子'), 'kiwifruit': ('new_04', '猕猴桃'),
           'bulb': ('lightbulb', '灯泡'), 'Sponge': ('new_25', '厨房海绵'),
           'pencil_case': ('new_22', '金属文具盒')}
ADD = {
    'chip_tube': ('phone_chip_tube', '薯片筒', '薄壁与脆弱结构'),
    'Mouthwash': ('phone_mouthwash', '漱口水瓶', '坚固物体'),
    'Cookie': ('phone_cookie_pack', '袋装饼干', '薄壁与脆弱结构'),
    'Coffee_Box': ('phone_coffee_box', '咖啡纸盒', '薄壁与脆弱结构'),
    'Cupcake_Box': ('phone_cupcake_liner', '空蛋糕纸托', '薄壁与脆弱结构'),
    'Squeeze_toy': ('phone_squeeze_toy', '软捏捏玩具', '柔软可压缩'),
    'Crisps': ('phone_crisps', '单片薯片', '薄壁与脆弱结构'),
    'Mini_bread': ('phone_mini_bread', '小面包', '柔软可压缩'),
}


def read(path):
    return json.loads(path.read_text())


def rel(path):
    return path.relative_to(ROOT).as_posix()


def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def tet_worker(name, *, folder=None, surface="smoke.obj"):
    import numpy as np
    import tetgen
    import trimesh
    from scipy.spatial import cKDTree

    folder=folder or DEST/name
    p=read(folder/'physics.json')
    mesh=trimesh.load(folder/surface,force='mesh',process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise ValueError('expected a positive-volume closed surface')
    shell=p['geometry']['thin_shell']
    # Same TetGen options as the package's native.py smoke path. Q only quiets output.
    switches='pQ' if shell else 'pq1.3/7a'+format(mesh.volume/500,'.16f')+'YQ'
    if surface != 'smoke.obj':
        from scripts.phone_physics.elastic import proxy
        mesh,_=proxy(mesh)
        switches='pq1.3/7YQa'+format(mesh.volume/500,'.14f')
    vertices,tets,*_=tetgen.TetGen(np.asarray(mesh.vertices,dtype=np.float64),
        np.asarray(mesh.faces,dtype=np.int32)).tetrahedralize(switches=switches)
    vertices=np.asarray(vertices,dtype=np.float64);tets=np.asarray(tets,dtype=np.int32)
    elem=vertices[tets]
    vol=np.einsum('ij,ij->i',np.cross(elem[:,1]-elem[:,0],elem[:,2]-elem[:,0]),elem[:,3]-elem[:,0])/6
    if not np.isfinite(vol).all() or not (vol>0).all():
        raise ValueError('tetrahedra are nonfinite or not positively oriented')
    relative_error=abs(float(vol.sum())/mesh.volume-1)
    if relative_error > .001:raise ValueError(f'tetrahedra volume mismatch: {relative_error:g}')
    distances,indices=cKDTree(vertices).query(mesh.vertices)
    if distances.max()>1e-6 or len(set(indices.tolist()))!=len(indices):
        raise ValueError(f'proxy vertices not uniquely mapped into tetrahedra: {distances.max():g}')
    candidate=folder/'candidate_tets.npz'
    np.savez_compressed(candidate,vertices_m=vertices,tetrahedra=tets)
    result={'status':'pass_static_mesh_checks','tetrahedra':len(tets),'vertices':len(vertices),
        'tetgen_switches':switches,'tet_volume_m3':float(vol.sum()),
        'proxy_volume_m3':float(mesh.volume),'volume_relative_difference':relative_error,
        'implied_mass_g':float(vol.sum()*p['estimated']['density_kg_m3']*1000),
        'surface_mapping_max_error_m':float(distances.max()),'min_tet_volume_m3':float(vol.min()),
        'path':rel(candidate),'sha256':checksum(candidate),
        'note':f'以 {surface} 的等体积按压代理生成，完成静态几何检查。' if surface!='smoke.obj' else '按原始 smoke 网格及同等 TetGen 选项新生成的候选；仅几何检查，非原 native_check 的体网格回放，也不代表抓取动态验证。'}
    (folder/'candidate_tets_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)


def build_tets(soft_names):
    LOG.mkdir(parents=True,exist_ok=True)
    results={}
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    for name in soft_names:
        log=LOG/f'{name}_tet.log'
        try:
            p=subprocess.run([sys.executable,__file__,'--tet-worker',name],cwd=ROOT,env=env,
                             capture_output=True,text=True,timeout=180)
            log.write_text(p.stdout+p.stderr,errors='replace')
            audit=DEST/name/'candidate_tets_audit.json'
            if p.returncode==0 and audit.exists():results[name]=read(audit)
            else:results[name]={'status':'failed','returncode':p.returncode,'log':rel(log)}
        except subprocess.TimeoutExpired as e:
            output=e.stdout or b''
            log.write_bytes(output if isinstance(output,bytes) else output.encode())
            results[name]={'status':'timeout','log':rel(log)}
        print(name,results[name]['status'],flush=True)
    (LOG/'tet_audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    return results


def field(value,kind,source,note,**kwargs):
    return {'value':value,'kind':kind,'source':source,'note':note,**kwargs}


def make_record(name, old, tet_results):
    folder=DEST/name;p=read(folder/'physics.json');info=read(folder/'info.json')
    native=read(folder/'native_check.json');settings=read(folder/'genesis.json');obj=read(folder/'object.json')
    pid,label=REPLACE[name] if old else ADD[name][:2]
    group=old['group'] if old else ADD[name][2]
    soft=p['estimated']['model']=='fem'
    source=rel(folder/'physics.json');object_source=rel(folder/'object.json')
    geo={'path':rel(folder/f'{name}.glb'),'surface_obj':rel(folder/'smoke.obj'),
         'closed_surface_ply':rel(folder/f'{name}_surface.ply'),'bbox_mm':info['xyz_mm'],
         'source':object_source,'status':'phone_reconstruction_geometry_and_smoke_proxy',
         'visual_frame':'GLB +Y up','physics_frame':'OBJ/PLY +Z up','unit':'m',
         'frame_warning':'GLB 与 OBJ/PLY 的上方向不同；加载时必须按各格式的坐标约定对齐，不能无变换叠加。',
         'native_check':rel(folder/'native_check.json'),'native_check_scope':'3 个重力步，无地面、手指和抓取；不是接触动力学验收。',
         'proxy_note':'smoke.obj 为来源包既有仿真代理，不是原始完整视觉网格。'}
    tet=tet_results.get(name)
    if soft and tet and tet['status']=='pass_static_mesh_checks':
        geo.update(tetrahedra_npz=tet['path'],tetrahedra_sha256=tet['sha256'])
    mass_g=p['measured_mass_kg']*1000
    ratio_notes='尺寸由 object.json 标注并约束重建；部分尺寸在原文件中注明为估计，轴向信息见 info.json。'
    par={'bbox_mm':field(info['xyz_mm'],'reconstructed_bbox_from_partly_estimated_annotation',rel(folder/'info.json'),ratio_notes,unit='mm'),
         'mass_g':field(mass_g,'real_measured_mass',object_source,'来源包记录为实物称重；当前数值未经本次重新测量。',unit='g'),
         'reference_friction':field(p['estimated']['friction'],'visual_prior_estimate',source,
             '来源 astra_visual 先验；未完成 XHand 临界滑移标定，不是实测摩擦。',original_source=p['sources']['friction']),
         'xhand_contact_friction':None,
         'young_modulus_kPa':None,'poisson_ratio':None,
         'density_kg_m3':field(p['estimated']['density_kg_m3'],'measured_mass_over_reconstructed_volume',source,
             '称重质量除以重建封闭网格体积；非直接密度实测。',unit='kg/m3'),
         'damage_force_N':None}
    if soft:
        es=p['sources']['E_Pa'];ekind='interaction_estimate_includes_finger_compliance' if es in ('two_contact_proxy','mesh_compression') else 'visual_prior_estimate'
        enote=('双指与物体的等效响应估计，包含指垫柔顺性及接触假设；不是单独测得的材料真值。' if ekind.startswith('interaction') else 'astra_visual 先验估计；不是物体材料实测。')
        par['young_modulus_kPa']=field(p['estimated']['E_Pa']/1000,ekind,source,enote,unit='kPa',original_source=es,original_value_Pa=p['estimated']['E_Pa'])
        par['poisson_ratio']=field(p['estimated']['nu'],'visual_prior_estimate',source,'未标定横向应变；泊松比沿用先验。',original_source=p['sources']['nu'])
    if old and old['parameters'].get('damage_force_N'):
        d=copy.deepcopy(old['parameters']['damage_force_N'])
        d['note']=d.get('note','')+' 此区间来自替换前对象，换为真实重建对象后仅作历史经验候选，须重新验证。'
        d['transfer_status']='legacy_range_transferred_unvalidated_for_new_instance'
        par['damage_force_N']=d
    record={'id':pid,'name':label,'group':group,
        'representation':'deformable_candidate' if soft else 'rigid_candidate',
        'geometry_source':object_source,'geometry_source_record':geo,
        'asset_paths':{'path':geo['path'],'surface_obj':geo['surface_obj'],'closed_surface_ply':geo['closed_surface_ply'],
                       'physics':source,'genesis':rel(folder/'genesis.json'),'object':object_source,
                       'native_check':geo['native_check']},
        'visual_preview_path':geo['path'],'tetrahedral_candidate_path':geo.get('tetrahedra_npz'),
        'parameters':par,'source_package':rel(folder),
        'genesis_source_settings':settings,
        'integration_status':'offline_selected_not_integrated_or_grasp_validated',
        'notes':p.get('warnings',[])+[ratio_notes,'来源包 native_check 仅为无接触短时重力检查，不是抓取验证。',
            '损伤阈值未由本次实物测得；新物体留空，替换物体的历史区间需重新验证。'],
        'selection_status':'手机重建实物；用户指示替换' if old else '手机重建实物；用户指示新增'}
    if soft and not geo.get('tetrahedra_npz'):
        record['notes'].append('体网格候选生成未通过静态检查；不得视作 Genesis FEM 就绪。')
    if soft:
        record['asset_paths']['tetrahedra_npz']=geo.get('tetrahedra_npz')
    if old:
        record['replaced_baseline']={'id':old['id'],'name':old['name'],'baseline_manifest':rel(BASE),
                                      'previous_record':copy.deepcopy(old)}
    if name=='orange':record['notes'].append('用户明确指示以实物橘子替换旧橙子；不能把二者视为同一实物。')
    if name=='pencil_case':record['notes'].append('用户明确确认实物是金属文具盒，并指示替换旧金属文具盒。')
    if name=='Crisps':record['notes'].append('实物为单片薯片；尺寸和脆裂可能使 XHand 抓取困难，刚体仿真不会物理破裂。')
    if name=='Cupcake_Box':record['notes'].append('这是空蛋糕纸托，不是杯子蛋糕；薄壳 FEM 与来源 dt=0.0001 s 设置需单独检查。')
    return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tet-worker');args=parser.parse_args()
    if args.tet_worker:
        tet_worker(args.tet_worker);return
    if not SRC.exists() or not BASE.exists():raise FileNotFoundError('missing source package or baseline manifest')
    checks=subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd=SRC,capture_output=True,text=True)
    if checks.returncode:raise RuntimeError('phone asset checksum failure: '+checks.stdout+checks.stderr)
    if DEST.exists():raise FileExistsError(f'Output already exists: {DEST}; choose a new version instead of overwriting.')
    shutil.copytree(SRC,DEST)
    with (SRC/'parameters.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    by_name={r['name']:r for r in rows}
    assert set(by_name)==set(REPLACE)|set(ADD) and len(rows)==15
    # Keep the source mesh audit separate from the subset selected for simulation.
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT/'dataset_release/51'))
    from risk_mvp.frontend.phone15 import PHONE19_SOFT_IDS
    from phone_policy import apply_phone_policy
    from phone_updates import apply_updates
    source_fem=[r['name'] for r in rows if r['model']=='fem']
    tet_results=build_tets(source_fem)
    baseline=read(BASE);data=copy.deepcopy(baseline)
    assert len(data['objects'])==43
    old_by_id={x['id']:x for x in baseline['objects']}
    replacement_records={ident:make_record(name,old_by_id[ident],tet_results) for name,(ident,_) in REPLACE.items()}
    data['objects']=[replacement_records.get(x['id'],x) for x in data['objects']]
    for name in ADD:data['objects'].append(make_record(name,None,tet_results))
    assert len(data['objects'])==51 and len({x['id'] for x in data['objects']})==51
    data['version']='dataset_51_phone_reconstruction_v1'
    data['created_local_date']='2026-12-17'
    data['baseline_manifest']=rel(BASE)
    data['status']='51 个离线候选：7 个由用户确认的替换，8 个新增；未接入旧训练；真实模型的接触和损伤仍待验证。'
    data['object_count']=len(data['objects'])
    data['historical_adaptation_ids']=data.get('selected_adaptation_ids',[])
    data['selected_adaptation_ids']=[i for i in data['historical_adaptation_ids'] if i not in replacement_records]
    data['phone_integration']={'source_package':rel(SRC),'asset_copy':rel(DEST),'source_zip':rel(ROOT/'outputs/phone_assets_v1.zip'),
        'replacement_count':len(REPLACE),'added_count':len(ADD),'user_decisions':{'orange':'橘子替换原橙子','Mini_bread':'新增，保留原四种面包','pencil_case':'确认金属，替换原金属文具盒'},
        'tetrahedra_results':tet_results,'friction_note':'所有 15 个物体的摩擦来自视觉先验而非 XHand 实测；软体 Genesis friction_mu 是接触耦合参数。',
        'native_check_note':'每个来源包原 native_check 为无接触 3 步重力烟雾检查，不能证明落地稳定或抓取成功。'}
    new_files=[]
    for path in sorted(p for p in DEST.rglob('*') if p.is_file()):
        new_files.append({'path':rel(path),'size_bytes':path.stat().st_size,'sha256':checksum(path)})
    data['phone_integration']['asset_files']=new_files
    apply_updates(data)
    apply_phone_policy(data, PHONE19_SOFT_IDS)
    file=ROOT/'docs/dataset_51_phone_reconstruction_v1.json'
    file.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (DEST/'dataset_manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print('DONE',len(data['objects']),'objects,',data['phone_integration']['replacement_count'],'replaced,',len(ADD),'added, phone FEM',len(PHONE19_SOFT_IDS),'source tet pass',sum(x['status']=='pass_static_mesh_checks' for x in tet_results.values()),flush=True)


if __name__=='__main__':main()
