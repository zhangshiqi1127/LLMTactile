#!/usr/bin/env python3
"""Build a disabled, source-backed 48-object reconstruction manifest."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
V9 = DOCS / 'dataset_48_nominal_parameter_review_v9.json'
SQUASH = ROOT / 'risk_mvp/assets/expansion_48/squash_v1'

MAPPING = {
    '012_strawberry': 'strawberry', '015_peach': 'peach',
    '014_lemon': 'lemon', '018_plum': 'plum', 'new_01': 'banana',
    'new_02': 'apple', 'new_03': 'orange', 'new_04': 'kiwi',
    'new_05': 'pear', 'new_06': 'tomato', 'new_07': 'eggplant',
    'new_08': 'pepper',
}
SOFT = {'bread_cinnamon_roll': 'pastry001', 'bread_braid': 'pastry003',
        'bread_kaiser': 'pastry011', 'bread_sesame_ring': 'pastry005',
        'new_27': 'pastry009'}
YCB = {'005_tomato_soup_can': 349.0, '056_tennis_ball': 58.0,
       'new_17': 171.0, 'new_18': 97.0, 'new_23': 118.0}


def ref(value, kind, source, note, **extras):
    return {'value': value, 'kind': kind, 'source': source, 'note': note, **extras}


def main():
    old = json.loads(V9.read_text())
    assert len(old['objects']) == 48
    classes = {r['class_name']: r for r in csv.DictReader((SQUASH / 'class_properties.csv').open())}
    geo = {r['id']: r for r in json.loads((SQUASH / 'geometry_report.json').read_text())}
    official_geo = {r['id']: r for r in json.loads((SQUASH / 'official_sim_geometry_report.json').read_text())}
    selected = {r['class']: r for r in json.loads((SQUASH / 'instance_selection.json').read_text())}
    tets = {r['id']: r for r in json.loads((SQUASH / 'tetrahedralization_report.json').read_text())['objects']}
    representations = json.loads((DOCS / 'dataset_48_representation.json').read_text())
    materials = json.loads((ROOT / 'configs/v1/softvtbench_materials.json').read_text())['materials']
    source = 'https://cave.cs.columbia.edu/repository/Squash/downloads'
    ycb_source = 'https://publications.ri.cmu.edu/storage/publications/pub_files/2015/8/ycb_journal_v26.pdf'
    soft_source = 'https://github.com/TuojingAI/SoftVTBench/blob/main/tools/bake_eval_asset_materials.py'
    out = []
    for old_obj in old['objects']:
        oid = old_obj['id']
        representation = representations.get(oid, {})
        obj = {'id': oid, 'name': old_obj['name'], 'group': old_obj['group'],
               'enabled': False,
               'geometry': {'path': representation.get('path'),
                            'bbox_mm': old_obj['bbox_mm'], 'status': 'legacy_geometry_unvalidated'},
               'mass_g': None, 'reference_contact_friction': None,
               'xhand_contact_friction': None, 'young_modulus_kPa': None,
               'poisson_ratio': None, 'density_kg_m3': None,
               'damage_force_N': ref(old_obj['damage']['scenario_force_N'], 'legacy_scenario_candidate',
                                     'docs/dataset_48_nominal_parameter_review_v9.json',
                                     '按用户要求沿用旧版单接触区域经验范围；不是对应实物实测，几何改变后需要复核。',
                                     criterion=old_obj['damage']['criterion'], enabled=False),
               'notes': ['除用户要求沿用的损伤力候选外，未列入此版本的旧参数不自动沿用。']}
        if oid in MAPPING:
            class_name = MAPPING[oid]
            row = classes[class_name]
            index = selected[class_name]['selected']['id']
            info = geo[index]
            sim = official_geo[index]
            obj['geometry'] = {'path': info['decoded_glb'], 'surface_obj': sim['mesh'],
                               'original_glb': info['source'], 'bbox_mm': sim['bbox_mm'],
                               'source': source, 'status': 'tet_candidate_static_checks_passed_dynamic_unvalidated',
                               'watertight': sim['watertight'], 'volume_cm3': sim['volume_cm3'],
                               'tetrahedra_npz': tets[index]['path'],
                               'tetrahedra_sha256': tets[index]['sha256'],
                               'preview_bbox_max_relative_diff': sim['preview_bbox_max_relative_diff'],
                               'preview_bounds_max_absolute_diff_mm': sim['preview_bounds_max_absolute_diff_mm'],
                               'instance_id': index,
                               'selection_rule': '选取闭合网格中体积最接近 Squash 类别统计体积者',
                               'class_volume_relative_diff': selected[class_name]['selected']['relative_error']}
            obj['mass_g'] = ref(float(row['mass_g']), 'class_summary', source,
                '类别统计值；不是该扫描实例的测量质量。', p05=float(row['mass_p05_g']), p95=float(row['mass_p95_g']))
            obj['young_modulus_kPa'] = ref(float(row['E_kPa']), 'class_estimate_from_measurement', source,
                '基于压缩、Hertz 模型和传感器弹性的类别估计；非该实例测量值，且取决于泊松比假设。',
                p05=float(row['E_p05_kPa']), p95=float(row['E_p95_kPa']))
            obj['poisson_ratio'] = ref(0.48, 'author_simulation_assumption',
                'https://arxiv.org/html/2610.11221',
                '论文仿真统一假设 ν=0.48，并非测量值；需核实发布的 E 表与该假设一致。')
            obj['reference_contact_friction'] = ref(float(row['mu_amontons']), 'class_reference_pair', source,
                'Amontons 模型，果蔬—GelSight Mini 接触；不是 XHand 系数。',
                contact_surface='GelSight Mini gel', model='Amontons',
                bowden_tabor_mu=float(row['mu_bowden_tabor']),
                interfacial_shear_strength_kPa=float(row['tau_bowden_tabor_kPa']))
            obj['density_kg_m3'] = ref(float(row['apparent_density_kg_m3']), 'class_summary', source,
                '类别表观密度；与该扫描实例的质量、体积不是同一实例配对值。',
                p05=float(row['apparent_density_p05_kg_m3']), p95=float(row['apparent_density_p95_kg_m3']))
            obj['notes'] += ['类别统计值与扫描实例不配对；需校准或用类别分布。',
                             '损伤力为沿用旧版的经验候选，XHand 摩擦未提供；泊松比为作者仿真假设，不能直接作为可训练物体。',
                             '已有体网格静态候选；FEM 仍需材料匹配和 Genesis 数值稳定性检查，旧版刚体设置不能体现 E。']
        elif oid in SOFT:
            material = materials[SOFT[oid]]
            obj['young_modulus_kPa'] = ref(material['E']/1000, 'simulation_parameter_borrowed', soft_source,
                f"借 {SOFT[oid]}；其仿真几何不同，非该实物实测。")
            obj['poisson_ratio'] = ref(material['nu'], 'simulation_parameter_borrowed', soft_source,
                f"借 {SOFT[oid]}；非该物体测量。")
            obj['density_kg_m3'] = ref(material['rho'], 'simulation_parameter_borrowed', soft_source,
                f"借 {SOFT[oid]}；与当前几何组合需实测验证。")
            obj['source_simulation_material_friction'] = ref(1.5, 'source_physx_material_parameter', soft_source,
                'SoftVTBench 对软体材料设置的动态摩擦属性；不是直接测量的 XHand 接触系数，不可不经适配直接等同 Genesis 有效摩擦。')
            assert representation['closed'] and representation['solid_orientation']
            volume = representation['volume_cm3']
            obj['mass_g'] = ref(round(volume * material['rho']/1000, 4), 'derived_from_borrowed_density',
                soft_source, '当前闭合外表面体积 × 借用密度；非实测，也不是原 SoftVTBench 对应几何的质量。',
                volume_cm3=volume)
            obj['notes'] += ['仿真 E、ν、密度成套借用，几何不同且未完成真机标定。',
                             '不把 SoftVTBench 形变统计阈值当成真实破坏力。']
        elif oid in YCB:
            obj['mass_g'] = ref(YCB[oid], 'dataset_reference_mass', ycb_source,
                'YCB 同名物体的记录值；须核对扫描版本、填充状态与真实实验物。')
            if oid == 'new_18':
                obj['notes'].append('YCB 表内食品盒尺寸与当前扫描包围盒存在差异，质量和几何对应关系待核。')
        elif oid == 'new_22':
            src = 'risk_mvp/assets/expansion_48/projectsim/hinged_pencil_case/simready_usd/hinged_pencil_case.json'
            data = json.loads((ROOT / src).read_text())['physics']
            obj['geometry'] = {'path': src.replace('.json', '.usd'), 'bbox_mm': [231.3, 99.3, 34.0],
                               'status': 'original_usd_runtime_dynamics_unvalidated',
                               'legacy_visual_path': representation.get('path')}
            obj['mass_g'] = ref(data['mass_kg']*1000, 'source_simulation_estimate', src,
                '未缩放源模型；VLM 分件估计，不是实测。', link_masses_g={
                    n: x['mass_kg']*1000 for n,x in data['articulation']['links'].items()})
            obj['reference_contact_friction'] = ref(data['dynamic_friction'], 'source_material_table_pair', src,
                '干燥钢表面的静/动摩擦表值，不是 XHand 接触。', static=data['static_friction'],
                contact_surface=data['friction_convention'])
            obj['notes'].append('采用原始 USD，原铰链、碰撞及质量分布在 Genesis 中的运行语义尚未验证。')
        elif oid == 'new_12':
            src = 'risk_mvp/assets/expansion_48/projectsim/clamshell_food_container/simready_usd/clamshell_food_container.json'
            data = json.loads((ROOT / src).read_text())['physics']
            obj['geometry'] = {'path': src.replace('.json', '.usd'), 'bbox_mm': [238.0, 245.0, 82.0],
                               'status': 'original_usd_runtime_dynamics_unvalidated',
                               'legacy_resized_visual_path': representation.get('path')}
            obj['mass_g'] = ref(data['mass_kg']*1000, 'source_simulation_estimate', src,
                '源模型原始约 24 cm 尺度的 VLM 分件质量估计，不是实测。', link_masses_g={
                    n: x['mass_kg']*1000 for n,x in data['articulation']['links'].items()})
            obj['reference_contact_friction'] = ref(data['dynamic_friction'], 'source_material_table_pair', src,
                '干燥钢表面的静/动摩擦表值，不是 XHand 接触。', static=data['static_friction'],
                contact_surface=data['friction_convention'])
            obj['notes'].append('源 USD 约 24 cm；XHand 可抓性尚未确认。原约 15 cm 缩小版不能直接使用 72.3 g。')
        elif oid == '061_foam_brick':
            obj['notes'].append('YCB 两份资料的泡沫块质量分别为 28 g 和 59 g，未核实版本，不取任一值。')
        out.append(obj)
    doc = {'version': 'source_reconstruction_v1', 'enabled': False,
           'status': '来源优先的独立候选；非运行时配置，未进行真机标定或抓取验证',
           'baseline': str(V9.relative_to(ROOT)), 'source_csv_sha256': hashlib.sha256((SQUASH/'class_properties.csv').read_bytes()).hexdigest(),
           'rules': ['保留同类数据集数值的真实证据级别，不把类别统计当作实例测量。',
                     '48 项损伤力沿用 v9 经验区间且保持禁用；XHand 接触摩擦仍待适配。',
                     '密度和质量必须与选定网格一致；不把类别密度与类别质量假设为同一实例。'],
           'objects': out}
    (DOCS/'dataset_48_source_reconstruction_v1.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2)+'\n')
    print('Wrote 48 disabled records; Squash=', len(MAPPING), 'SoftVTBench=', len(SOFT),
          'YCB=', len(YCB), 'projectsim=2')


if __name__ == '__main__':
    main()
