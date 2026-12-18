#!/usr/bin/env python3
"""Archive the user-selected 44 offline candidates, with field provenance."""
import copy
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from pxr import Sdf, UsdUtils

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
OUT = ROOT / 'risk_mvp/assets/dataset_44_snapshot_v1'
master_path = DOCS / 'dataset_44_candidates_confirmed_v1.json'
master = json.loads(master_path.read_text())
objects = master['objects']
assert len(objects) == 44 and len({o['id'] for o in objects}) == 44
assert not master['enabled'] and not any(o['enabled'] for o in objects)
bowl = next(o for o in objects if o['id'] == 'ext_008_plastic_bowl')
assert bowl['damage_force_N']['value'] == [16, 60]
old = json.loads((DOCS / 'dataset_43_candidates_v1.json').read_text())
assert objects[:43] == old['objects']

v3 = {o['id']: o for o in json.loads((DOCS / 'dataset_48_parameter_candidates_v3.json').read_text())['objects']}
rendered = {o['id']: o for o in json.loads((ROOT / 'docs_figs/dataset_43_equal_scale_v1/manifest.json').read_text())['objects']}
selection = {f'new_{i:02d}': o for i, o in enumerate(json.loads((DOCS / 'dataset_48_selection.json').read_text())['objects'], 1)}
credits = json.loads((ROOT / 'configs/v1/objaverse_assets/credits.json').read_text())

files = {}
issues = []

def collect(path, reason, owner=None):
    path = Path(path)
    path = path if path.is_absolute() else ROOT / path
    try:
        rel = path.relative_to(ROOT).as_posix()
    except ValueError:
        issues.append({'object': owner, 'path': str(path), 'reason': '外部依赖不在项目内'})
        return
    if not path.is_file():
        issues.append({'object': owner, 'path': rel, 'reason': '引用的文件不存在'})
        return
    entry = files.setdefault(rel, {'reasons': set(), 'objects': set()})
    entry['reasons'].add(reason)
    if owner:
        entry['objects'].add(owner)

def collect_deps(path, owner):
    p = ROOT / path
    if not p.exists():
        return
    suffix = p.suffix.lower()
    if suffix == '.obj':
        for line in p.read_text(errors='replace').splitlines():
            if line.startswith('mtllib '):
                dep = p.parent / line[7:].strip()
                collect(dep, 'OBJ 材质依赖', owner)
                if dep.exists():
                    for mline in dep.read_text(errors='replace').splitlines():
                        parts = mline.split(maxsplit=1)
                        if len(parts) == 2 and (parts[0].startswith('map_') or parts[0] in ('bump', 'disp', 'decal')):
                            collect(dep.parent / parts[1], 'MTL 贴图依赖', owner)
    elif suffix == '.xml':
        try:
            node = ET.parse(p).getroot()
            compiler = node.find('compiler')
            meshdir = compiler.get('meshdir', '') if compiler is not None else ''
            texdir = compiler.get('texturedir', '') if compiler is not None else ''
            for e in node.iter():
                if e.get('file'):
                    directory = meshdir if e.tag == 'mesh' else texdir if e.tag == 'texture' else ''
                    f = p.parent / directory / e.get('file')
                    collect(f, f'MJCF {e.tag} 依赖', owner)
                    if f.suffix.lower() == '.obj' and f.exists():
                        collect_deps(f.relative_to(ROOT).as_posix(), owner)
        except ET.ParseError as exc:
            issues.append({'object': owner, 'path': path, 'reason': f'XML 解析失败：{exc}'})
    elif suffix in ('.usd', '.usda', '.usdc'):
        try:
            layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(p)))
            for dep in layers:
                if dep.realPath and Path(dep.realPath) != p:
                    collect(dep.realPath, 'USD 图层依赖', owner)
            for dep in assets:
                collect(dep, 'USD 资源依赖', owner)
            for dep in unresolved:
                issues.append({'object': owner, 'path': str(dep), 'reason': 'USD 未解析依赖'})
        except Exception as exc:
            issues.append({'object': owner, 'path': path, 'reason': f'USD 依赖检查失败：{exc}'})

entries = []
for o in objects:
    oid, g = o['id'], o['geometry']
    assert g.get('path') and len(g.get('bbox_mm', [])) == 3
    assert o.get('mass_g', {}).get('value') is not None
    friction = o.get('reference_contact_friction') or o.get('source_simulation_material_friction')
    assert friction and friction.get('value') is not None
    assert len(o.get('damage_force_N', {}).get('value', [])) == 2
    deformable = o.get('young_modulus_kPa') is not None
    if deformable:
        assert all(o.get(k, {}).get('value') is not None for k in ('young_modulus_kPa', 'poisson_ratio', 'density_kg_m3'))
    explicit = {}
    for key, value in g.items():
        if isinstance(value, str) and value.startswith(('risk_mvp/', 'configs/')) and not value.startswith('http'):
            collect(value, f'geometry.{key}', oid)
            explicit[key] = value
            collect_deps(value, oid)
    # Four breads and the cupcake have valid existing FEM files omitted by old geometry records.
    tet = g.get('tetrahedra_npz')
    if deformable and not tet:
        candidate = f'risk_mvp/assets/expansion_48/preflight_v1/meshes/{oid}/fem_candidate_tets.npz'
        if (ROOT / candidate).is_file():
            tet = candidate
            collect(tet, '已有四面体候选（补录）', oid)
    if deformable and not tet:
        issues.append({'object': oid, 'path': None, 'reason': '未找到已记录的四面体候选'})
    preview = None
    if oid in rendered and rendered[oid]['display_source'] == 'baseline visual, checked against current extent':
        preview = v3[oid]['geometry_path']
        collect(preview, '已核对尺寸的彩色预览几何', oid)
        collect_deps(preview, oid)
    gsource = g.get('source')
    if not gsource and oid in credits:
        gsource = credits[oid]['url'] + '（Objaverse 外观，项目导出并生成仿真几何）'
    if not gsource and oid in selection:
        gsource = selection[oid].get('source')
        # The current USD is the original, not the small legacy visual.
        if oid == 'new_12':
            gsource = 'ProjectSim simready-assets: clamshell_food_container（见 docs/dataset_48_source_reconstruction_v1.md）'
        if oid == 'new_22':
            gsource = 'ProjectSim simready-assets: hinged_pencil_case（见 docs/dataset_48_source_reconstruction_v1.md）'
        if oid == 'new_14':
            gsource = 'Grab3D milkshake-glass 场景中拆出的威化卷，项目放宽横截面（见 docs/dataset_48_visual_preparation.md）'
    if not gsource:
        gsource = '早期项目资产；精确原始来源待核对（见 docs/dataset_48_readiness.md）'
    damage = copy.deepcopy(o['damage_force_N'])
    if oid in {'ext_002_carrot', 'ext_003_corn', 'ext_006_dragonfruit'}:
        damage['review_status'] = '用户已认可新增物体的整体损伤排序；原 kind 中 unreviewed 为历史标记，区间仍是跨物体经验值。'
    entries.append({
        'id': oid, 'name': o['name'], 'group': o['group'],
        'representation': 'deformable_candidate' if deformable else 'rigid_candidate',
        'geometry_source': gsource, 'geometry_source_record': g, 'asset_paths': explicit,
        'visual_preview_path': preview, 'tetrahedral_candidate_path': tet,
        'parameters': {'bbox_mm': {'value': g['bbox_mm'], 'kind': 'selected_geometry_bbox', 'source': gsource},
            'mass_g': o['mass_g'], 'reference_friction': friction,
            'xhand_contact_friction': o.get('xhand_contact_friction'),
            'young_modulus_kPa': o.get('young_modulus_kPa'), 'poisson_ratio': o.get('poisson_ratio'),
            'density_kg_m3': o.get('density_kg_m3'), 'damage_force_N': damage},
        'notes': o.get('notes', []), 'selection_status': o.get('selection_status', '已纳入当前离线清单'),
    })

for name in ('dataset_44_candidates_confirmed_v1.json', 'dataset_44_candidates_confirmed_v1.md',
             'dataset_43_provenance_review_v1.md', 'dataset_43_provenance_review_v1.json',
             'dataset_43_softvtbench_screen_v1.md', 'dataset_48_nominal_parameter_review_v9.json',
             'dataset_48_source_reconstruction_v1.md', 'dataset_48_source_reconstruction_v7.md',
             'dataset_48_selection.json', 'dataset_48_selection.md', 'dataset_48_visual_preparation.md'):
    collect(f'docs/{name}', '参数与资产历史来源记录')
collect('configs/v1/objaverse_assets/credits.json', '旧资产作者与来源记录')
for o in objects:
    parent = (ROOT / o['geometry']['path']).parent
    for fname in ('meta.yaml', 'LICENSE', 'audit.json'):
        p = parent / fname
        if p.is_file():
            collect(p, '资产来源及检查记录', o['id'])

OUT.mkdir(parents=True, exist_ok=True)
records = []
for rel, meta in sorted(files.items()):
    src, dst = ROOT / rel, OUT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()
    records.append({'path': rel, 'size_bytes': dst.stat().st_size, 'sha256': digest,
                    'roles': sorted(meta['reasons']), 'objects': sorted(meta['objects'])})

issues = list({(i['object'], i['path'], i['reason']): i for i in issues}.values())
manifest = {'version': 'dataset_44_snapshot_v1', 'created_local_date': '2026-12-16',
    'status': '本机离线快照；未接入训练，不宣称真实标定或动力学验证',
    'root_path': str(OUT.relative_to(ROOT)), 'parameters_source': 'docs/dataset_44_candidates_confirmed_v1.json',
    'object_count': len(entries), 'deformable_count': sum(e['representation'] == 'deformable_candidate' for e in entries),
    'files': records, 'issues': issues, 'objects': entries}
(OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
(DOCS / 'dataset_44_asset_parameter_manifest_v1.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
labels = {
    'class_summary': '类别统计', 'source_mujoco_mass': 'MuJoCo 仿真',
    'derived_from_borrowed_density': '借密度计算', 'source_simulation_estimate': '源仿真估计',
    'derived_class_density_times_selected_mesh_volume': '类别密度×网格',
    'derived_external_preset_density': '借密度计算', 'derived_from_borrowed_preset': '借预设计算',
    'similar_object_measured': '同类物体实测', 'similar_product': '同类商品',
    'user_specified_nominal_mass': '用户指定', 'other_product_portion_weight': '同类商品估算',
    'other_product_net_weight_divided_by_count': '同类商品估算', 'scaled_source_mass': '缩放源仿真值',
    'source_density_times_mesh_volume': '源密度×网格', 'source_simulation_configuration': '源仿真',
    'class_reference_pair': 'GelSight 类别拟合', 'source_mujoco_geom_parameter': 'MuJoCo 仿真',
    'source_physx_material_parameter': 'PhysX 仿真', 'external_category_simulation_preset': '跨材质仿真',
    'source_material_table_pair': '源材料表', 'user_reviewed_experience_estimate': '经验估计',
    'generic_simulator_preset': '通用仿真预设', 'similar_pair_measured_static_friction': '类似接触实测',
    'similar_object_soft_tactile_sensor_experiment': '其他物体实验', 'borrowed_gel_simulation_preset': '借凝胶仿真',
    'class_estimate_from_measurement': '类别实验拟合', 'simulation_parameter_borrowed': '借用仿真参数',
    'author_simulation_assumption': '论文仿真假设', 'source_tofu_simulation_nominal': '同类豆腐仿真',
    'legacy_scenario_candidate': '项目经验值', 'cross_object_experience_prior_unreviewed': '跨物体经验',
    'cross_source_virtual_review_range': '同类实验参考', 'user_ordered_experience_candidate': '用户排序的经验值',
    'user_confirmed_experience_range': '用户确认的经验值',
}
def fmt(p):
    if p is None:
        return '—'
    value = p['value']
    value = '–'.join(f'{v:g}' for v in value) if isinstance(value, list) else f'{value:g}'
    kind = labels.get(p.get('kind'), p.get('kind', '来源待核对'))
    source = p.get('source', '')
    link = source if source.startswith(('https://', 'http://')) else source[5:] if source.startswith('docs/') else ''
    return f'{value}（[{kind}]({link})）' if link else f'{value}（{kind}）'

lines = ['# 44 个物体：资产与参数台账', '',
    '这是当前离线数据集的保存版本；不接入旧训练配置。每个数值的来源类型单独标注，链接或完整记录保留在 [机器可读台账](dataset_44_asset_parameter_manifest_v1.json)。', '',
    '44 个均有模型路径、外包尺寸、质量、参考摩擦和损伤区间候选；损伤区间大多为经验值，蘑菇参考了同类实验。其中 **25 个按可变形候选记录了 E、泊松比和密度**，并各有体网格候选；另外 19 个按刚体记录。损伤不是物理破裂模型。', '',
    '表中摩擦取来源所示的配对实验或原模拟器材料值，**不是 XHand 接触标定值**；“类别”“借用”“经验”也不是该实例实测。E 为 kPa，ρ 为 kg/m³，损伤范围为 N。源参数的接触组合、阻尼、积分和求解设置仍需按目标仿真器配置验证。', '',
    '| 物体 | 尺寸 mm | 质量 g（来源） | 参考摩擦（来源） | E / ν / ρ（来源） | 损伤 N（来源） |',
    '|---|---|---|---|---|---|']
for entry in entries:
    p = entry['parameters']
    size = '×'.join(f'{v:g}' for v in p['bbox_mm']['value'])
    mat = '<br>'.join(fmt(p[k]) for k in ('young_modulus_kPa', 'poisson_ratio', 'density_kg_m3')) if p['young_modulus_kPa'] else '刚体 —'
    lines.append(f"| {entry['name']} | {size} | {fmt(p['mass_g'])} | {fmt(p['reference_friction'])} | {mat} | {fmt(p['damage_force_N'])} |")
lines += ['', '## 保存与后续替换', '',
    f"- [参数、路径、来源与 SHA-256 完整清单](dataset_44_asset_parameter_manifest_v1.json)：{len(entries)} 个实例、{len(records) + 1} 个文件；原始字段的 `kind`、`source`、`note` 保留。",
    '- 资产及参数本机副本：[dataset_44_snapshot_v1](../risk_mvp/assets/dataset_44_snapshot_v1/manifest.json)。按项目相对路径保存，原资产未移动。此目录被 Git 忽略，普通提交不会包含副本。',
    '- 未来添加真实资产时，应另存实物实例、采集方法、条件及每项实测值，保留此快照用于对照；类别值、计算值和模拟器预设不要覆盖成“实测”。',
    '- 果蔬的类别质量和密度不一定对应同一网格，需依据实际几何体积统一；果冻动态稳定性、XHand 摩擦和塑料碗抓取仍待验证。',
    '- 3 个 PRL 模型的独立 OBJ 引用不存在的 MTL：饼干纸盒、小食品盒、塑料碗。对应 MJCF 自带材质或贴图引用，OBJ 单独加载的材质需要另外补齐；未伪称这些依赖已保存。',
    '- 已校验副本中全部文件的 SHA-256；9 个 MJCF 已在 MuJoCo 编译，4 个 USD 的直接依赖可解析。资产副本不代表已确认所有上游许可或目标引擎可用，仍需 Genesis 导入及动力学验证。', '']
(DOCS / 'dataset_44_asset_parameter_register_v1.md').write_text('\n'.join(lines))
register_rel = 'docs/dataset_44_asset_parameter_register_v1.md'
register_dst = OUT / register_rel
shutil.copy2(ROOT / register_rel, register_dst)
records.append({'path': register_rel, 'size_bytes': register_dst.stat().st_size,
                'sha256': hashlib.sha256(register_dst.read_bytes()).hexdigest(),
                'roles': ['可读参数来源台账'], 'objects': []})
records.sort(key=lambda item: item['path'])
(OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
(DOCS / 'dataset_44_asset_parameter_manifest_v1.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
shutil.copy2(OUT / 'manifest.json', OUT / 'docs/dataset_44_asset_parameter_manifest_v1.json')
print(json.dumps({'objects': len(entries), 'deformable': manifest['deformable_count'], 'files': len(records),
                  'size_mb': round(sum(f['size_bytes'] for f in records) / 1e6, 1), 'issues': issues}, ensure_ascii=False, indent=2))
