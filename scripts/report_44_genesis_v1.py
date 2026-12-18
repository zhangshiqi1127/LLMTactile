#!/usr/bin/env python3
"""Summarize independent one-second Genesis import and settling diagnostics."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/risk_mvp/dataset44_genesis_validation_v1'
DATA = json.loads((ROOT / 'docs/dataset_44_asset_parameter_manifest_v1.json').read_text())
rows = []
for entry in DATA['objects']:
    path = OUT / entry['id'] / 'result.json'
    if not path.exists():
        rows.append({'id': entry['id'], 'name': entry['name'], 'group': entry['group'], 'assessment': '未运行'})
        continue
    raw = json.loads(path.read_text())
    row = {'id': entry['id'], 'name': entry['name'], 'group': entry['group'],
           'representation': entry['representation'], 'raw_status': raw.get('status'),
           'import_ok': bool(raw.get('scene_build_ok')), 'data': str(path.relative_to(ROOT)),
           'duration_s': raw.get('duration_s'), 'backend': raw.get('backend'), 'error': raw.get('error')}
    issues = []
    if raw.get('status') != 'pass':
        if raw.get('status') == 'dynamic_warning':
            issues.append('动力学异常')
        elif raw.get('scene_build_ok'):
            issues.append('已构建，但动力学检查中止')
        else:
            issues.append('导入构建失败')
    if raw.get('duration_s') != 1.0 or raw.get('completed_steps') != 200:
        issues.append('未完整运行 1 s')
    samples = raw.get('samples') or []
    if raw.get('finite') and samples:
        last = samples[-1]
        if last.get('min_z_m', 0.) > .01:
            issues.append('结束时离地超过 10 mm')
        if raw.get('representation') == 'rigid_candidate':
            speed = float(np.linalg.norm(last.get('velocity_m_s', [0, 0, 0])))
            row['final_speed_m_s'] = speed
            if speed > .05:
                issues.append('末段仍在明显运动（>5 cm/s）')
            if abs(samples[-1]['min_z_m'] - samples[0]['min_z_m']) < .0005:
                issues.append('未观察到下落，需检查根部是否固定')
    row['min_volume_ratio'] = raw.get('min_volume_ratio')
    row['max_inverted'] = raw.get('max_inverted')
    row['max_near_collapse'] = raw.get('max_near_collapse')
    if raw.get('max_near_collapse', 0) > 0 and raw.get('max_inverted', 0) == 0:
        issues.append('有接近塌缩的采样单元（体积比<0.1）')
    row['min_z_mm'] = raw.get('min_z_m', 0) * 1000
    row['loaded_mass_g'] = raw.get('loaded_mass_g')
    row['applied_mass_g'] = raw.get('applied_mass_g')
    row['effective_mass_g'] = raw.get('effective_mass_g')
    target = raw.get('physics_parameters', {}).get('mass_g_reference')
    if target and row['effective_mass_g'] is not None:
        row['mass_difference_pct'] = 100 * (row['effective_mass_g'] / target - 1)
    row['n_links'] = raw.get('n_links')
    row['geometry_warning'] = raw.get('geometry_warning')
    row['issues'] = issues
    row['assessment'] = '需排查' if issues else '基础检查通过'
    rows.append(row)

counts = dict(Counter(row['assessment'] for row in rows))
report = {'count': len(rows), 'counts': counts, 'objects': rows,
    'method': {'dt_s': .005, 'duration_s': 1., 'drop_clearance_m': .002,
        'samples': '每 0.05 s（20 Hz），不是每个物理步',
        'fem': '候选四面体重索引并经 Genesis 表面单元拆分；线性共转模型，使用台账 E、ν、ρ；Rayleigh α=.5 β=.0005',
        'rigid': 'MJCF/USD 读取源模型并显式设置候选质量；单 OBJ 使用凸包近似；地面摩擦仅为诊断设置',
        'limitations': ['不含 XHand 及施加载荷，不验证抓取和损伤', '离散采样不能排除子步翻转', '通过不等于物理真实性或真实物体标定', '源与目标引擎的摩擦及其他数值设置仍需单独适配']}}
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
lines = ['# 44 个物体：Genesis 导入与基础动力学检查', '',
    '独立场景运行，不修改旧训练配置。以下是 **2 mm 落地、1 s 静置**的基础诊断，不代表真实标定、手部接触或抓取测试。', '',
    f"当前结果：{counts.get('基础检查通过', 0)} 个基础检查通过，{counts.get('需排查', 0)} 个需排查，{counts.get('未运行', 0)} 个未运行。", '',
    '软体使用存档四面体、候选 E / ν / 密度和线性共转模型；每 0.05 s 抽样检查单元体积比，不能排除采样之间的翻转。刚体显式写入候选质量；单 OBJ 测试使用凸包，可能封闭杯口等空腔。没有验证所有独立视觉贴图。', '',
    '| 物体 | 表示 | 结果 | 关键观测 |', '|---|---|---|---|']
for r in rows:
    metrics = []
    if r.get('min_volume_ratio') is not None:
        metrics.append(f"最小体积比 {r['min_volume_ratio']:.3g}；翻转最多 {r['max_inverted']} 个")
    if r.get('final_speed_m_s') is not None:
        metrics.append(f"末段速度 {1000*r['final_speed_m_s']:.2f} mm/s")
    if r.get('issues'):
        metrics.extend(r['issues'])
    if r.get('error'):
        metrics.append(r['error'].replace('|', '/').replace('\n', ' ')[:200])
    lines.append(f"| {r['name']} | {'软体' if r.get('representation') == 'deformable_candidate' else '刚体'} | {r['assessment']} | {'；'.join(metrics) or '—'} |")
lines += ['', '## 边界与后续', '',
    '- 候选摩擦取自其他数据集或仿真设定，落地试验不能验证 XHand 接触摩擦；损伤力未参与测试。',
    '- 软体使用密度和体积决定的实际质量；原类别质量与其可能有差异，逐项记录于 `summary.json`。软体尚未计算质量加权质心速度，不能据此判定是否完全静止。',
    '- USD 多部件和可开口形状即使落地稳定，也不能据此证明铰链、内腔碰撞或薄壁变形正确。',
    '- 真机匹配、手指按压及抓取载荷下的稳定性尚待单独测试；静置不翻转不代表抓取不会翻转。',
    '', '[完整结果和逐项路径](../outputs/risk_mvp/dataset44_genesis_validation_v1/summary.json)；[复现脚本](../scripts/validate_44_genesis_v1.py)。', '']

lines += ['## 独立候选复测', '', '以下是独立的诊断候选，未覆盖 44 物体原始资产和参数。软体代理网格以体素近似原表面并匹配总体积，会改变局部细节；保留原视觉资产。', '',
    '| 物体 | 候选 | 1 s 测试结果 |', '|---|---|---|']
alternatives = [
    ('空铝饮料罐', '固定主部改为自由关节', 'dataset44_genesis_validation_v1_can_freebody/ext_007_empty_can/result.json'),
    ('猕猴桃', '1 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_v1/new_04/result.json'),
    ('草莓', '1 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_v1/012_strawberry/result.json'),
    ('草莓', '2 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_strawberry_v2/012_strawberry/result.json'),
    ('番茄', '2 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_v2/new_06/result.json'),
    ('茄子', '2 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_v2/new_07/result.json'),
    ('彩椒', '2 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_v2/new_08/result.json'),
    ('蘑菇', '2 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_v2/ext_001_mushroom/result.json'),
    ('玉米', '2 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_corn_v1/ext_003_corn/result.json'),
    ('火龙果', '2 mm 体素重网格', 'dataset44_genesis_soft_mesh_repair_dragonfruit_v1/ext_006_dragonfruit/result.json'),
    ('草莓', '2 mm 重网格、3 次 Newton 迭代及线搜索', 'dataset44_genesis_soft_mesh_repair_strawberry_v2_newton3/012_strawberry/result.json'),
]
for name, variant, rel in alternatives:
    path = ROOT/'outputs/risk_mvp'/rel
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    if result.get('max_inverted', 0) > 0:
        verdict = f"翻转最多 {result['max_inverted']} 个单元"
    elif result.get('max_near_collapse', 0) > 0:
        verdict = f"无翻转；最小体积比 {result['min_volume_ratio']:.3f}，存在接近塌缩单元"
    elif result.get('status') == 'pass':
        verdict = '通过基础检查'
        if result.get('min_volume_ratio') is not None:
            verdict += f"；最小体积比 {result['min_volume_ratio']:.3f}"
    else:
        verdict = result.get('error', result.get('status', '未完成')).splitlines()[0][:100]
    lines.append(f'| {name} | {variant} | {verdict}（[记录](../outputs/risk_mvp/{rel})） |')

lines += ['', '草莓另以 2 ms 步长复测，原网格和 1 mm、2 mm 代理仍出现翻转；stable Neo-Hookean 在当前 Genesis 隐式求解下编译失败，不能算作可用修复。番茄代理未翻转但存在接近塌缩单元。候选网格差异见 [草莓与猕猴桃](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v1/geometry_audit.json)、[其他果蔬](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_v2/geometry_audit.json)、[玉米](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_corn_v1/geometry_audit.json)和[火龙果](../outputs/risk_mvp/dataset44_genesis_soft_mesh_repair_dragonfruit_v1/geometry_audit.json)。', '',
    '## 小位移加载', '', '苹果、杯子蛋糕和果冻各进行一次固定底部、上部在 0.5 s 内压下 1 mm 的受控位移测试，再保持 0.5 s。它不包含手指、接触力或破坏过程；采样检查同样为 20 Hz。', '',
    '| 物体 | 结果 | 最小体积比 |', '|---|---|---|']
for oid in ('new_02', 'new_27', 'new_30'):
    path = ROOT/f'outputs/risk_mvp/dataset44_genesis_validation_v1_soft_press/{oid}/result.json'
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    ratio = f"{result['min_volume_ratio']:.3f}" if result.get('min_volume_ratio') is not None else '—'
    lines.append(f"| {result['name']} | {result['status']} | {ratio}（[记录](../outputs/risk_mvp/dataset44_genesis_validation_v1_soft_press/{oid}/result.json)） |")
lines += ['']
(ROOT/'docs/dataset_44_genesis_validation_v1.md').write_text('\n'.join(lines))
print(json.dumps(counts, ensure_ascii=False))
