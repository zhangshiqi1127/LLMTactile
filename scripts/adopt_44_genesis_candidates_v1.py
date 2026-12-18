#!/usr/bin/env python3
"""Record six user-approved Genesis adaptations without changing the old snapshot."""
import copy
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT/'risk_mvp/assets/dataset_44_snapshot_v1'
DEST = ROOT/'risk_mvp/assets/dataset_44_genesis_adapted_v1'
OUT = ROOT/'outputs/risk_mvp'
source = json.loads((SNAP/'manifest.json').read_text())
data = copy.deepcopy(source)
choices = {
    'new_04': 'dataset44_genesis_soft_mesh_repair_v1',
    'new_07': 'dataset44_genesis_soft_mesh_repair_v2',
    'new_08': 'dataset44_genesis_soft_mesh_repair_v2',
    'ext_001_mushroom': 'dataset44_genesis_soft_mesh_repair_v2',
    'ext_003_corn': 'dataset44_genesis_soft_mesh_repair_corn_v1',
}
changes = []
for oid, folder in choices.items():
    item = next(x for x in data['objects'] if x['id'] == oid)
    src = OUT/folder/oid
    result = json.loads((src/'result.json').read_text())
    assert result['status'] == 'pass' and result['duration_s'] == 1
    assert result['max_inverted'] == result['max_near_collapse'] == 0
    target = DEST/oid
    target.mkdir(parents=True, exist_ok=True)
    for name in ('proxy_surface.obj', 'proxy_tets.npz', 'geometry_audit.json'):
        shutil.copy2(src/name, target/name)
    surface = str((target/'proxy_surface.obj').relative_to(ROOT))
    tets = str((target/'proxy_tets.npz').relative_to(ROOT))
    old_geometry = item['geometry_source_record']
    audit = json.loads((target/'geometry_audit.json').read_text())
    item['previous_simulation_geometry'] = {'surface_obj': old_geometry.get('surface_obj'),
                                             'tetrahedral_candidate_path': item['tetrahedral_candidate_path']}
    old_geometry['surface_obj'] = surface
    old_geometry['tetrahedra_npz'] = tets
    old_geometry['tetrahedra_sha256'] = hashlib.sha256((target/'proxy_tets.npz').read_bytes()).hexdigest()
    old_geometry['simulation_bbox_mm'] = audit['proxy_bbox_mm']
    old_geometry['status'] = 'user_selected_proxy_basic_genesis_drop_test_passed'
    old_geometry['adaptation_note'] = ('用户确认使用此独立仿真网格；原视觉 GLB、材料和参数不变。'
                                       '体素重建会改变局部形状，仍待验证手指接触与抓取载荷。')
    item['tetrahedral_candidate_path'] = tets
    item['asset_paths']['surface_obj'] = surface
    item['asset_paths']['tetrahedra_npz'] = tets
    item['selected_adaptation'] = {'user_confirmed': True, 'test': str((src/'result.json').relative_to(ROOT)),
        'geometry_audit': str((target/'geometry_audit.json').relative_to(ROOT)),
        'min_volume_ratio_sampled': result['min_volume_ratio'], 'interpretation': '1 s 落地测试通过，不等于抓取或真实标定通过'}
    changes.append(oid)

item = next(x for x in data['objects'] if x['id'] == 'ext_007_empty_can')
rel_original = item['geometry_source_record']['path']
original = SNAP/rel_original
target = DEST/'ext_007_empty_can'
target.mkdir(parents=True, exist_ok=True)
shutil.copytree(original.parent/'meshes', target/'meshes', dirs_exist_ok=True)
tree = ET.parse(original)
root = tree.getroot()
body = root.find('./worldbody/body')
assert body.get('name') == 'base' and body.find('freejoint') is None
body.insert(0, ET.Element('freejoint', {'name': 'diagnostic_free_root'}))
adapted = target/'model_freebody.xml'
tree.write(adapted, encoding='unicode', xml_declaration=True)
rel = str(adapted.relative_to(ROOT))
item['previous_simulation_geometry'] = {'path': rel_original}
item['geometry_source_record']['path'] = rel
item['geometry_source_record']['status'] = 'user_selected_free_root_basic_genesis_drop_test_passed'
item['geometry_source_record']['adaptation_note'] = '为源固定主部添加自由关节；保留原始子关节、碰撞件和几何。'
item['asset_paths']['path'] = rel
can_test = OUT/'dataset44_genesis_validation_v1_can_freebody/ext_007_empty_can/result.json'
can_result = json.loads(can_test.read_text())
assert can_result['status'] == 'pass' and can_result['drop_motion_observed']
item['selected_adaptation'] = {'user_confirmed': True, 'test': str(can_test.relative_to(ROOT)),
    'interpretation': '为同源 MJCF 添加自由根关节；1 s 落地测试通过，抓取仍待检查'}
changes.append('ext_007_empty_can')

for oid in changes:
    item = next(x for x in data['objects'] if x['id'] == oid)
    repeat = OUT/'dataset44_genesis_adopted_v1'/oid/'result.json'
    if repeat.is_file():
        outcome = json.loads(repeat.read_text())
        item['selected_adaptation']['repeat_test'] = str(repeat.relative_to(ROOT))
        item['selected_adaptation']['repeat_status'] = outcome['status']
        item['selected_adaptation']['repeat_max_near_collapse'] = outcome.get('max_near_collapse')
        if outcome['status'] != 'pass':
            item['geometry_source_record']['status'] = 'user_selected_repeat_stability_warning'
            item['selected_adaptation']['warning'] = '重复测试出现异常，需继续排查；不能视为已稳定。'

data['version'] = 'dataset_44_genesis_adapted_v1'
data['status'] = '用户选择 6 个通过基础检查的独立候选；3 个原软体仍待修复，未接入训练。'
data['baseline_manifest'] = 'risk_mvp/assets/dataset_44_snapshot_v1/manifest.json'
data['selected_adaptation_ids'] = changes
# The baseline manifest's file hashes describe the frozen snapshot, not this
# selection. Keep them under their original scope and separately hash new files.
data['baseline_snapshot_file_hashes'] = data.pop('files')
data['adaptation_files'] = []
for path in sorted(p for p in DEST.rglob('*') if p.is_file() and p.name != 'manifest.json'):
    data['adaptation_files'].append({'path': str(path.relative_to(ROOT)), 'size_bytes': path.stat().st_size,
                                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
assert len(data['objects']) == 44 and len(changes) == 6
assert all(a['parameters'] == b['parameters'] for a,b in zip(data['objects'],source['objects']))
DEST.mkdir(parents=True, exist_ok=True)
(DEST/'manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
(ROOT/'docs/dataset_44_genesis_adapted_v1.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print('Saved 44-object offline selection; adopted', ', '.join(changes))
