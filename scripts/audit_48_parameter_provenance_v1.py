#!/usr/bin/env python3
"""Inventory recorded provenance, not a claim of material calibration."""
import argparse
import collections
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument('--v9',type=Path,default=ROOT.parent/'tactile-genesis-ag/docs/dataset_48_nominal_parameter_review_v9.json')
ap.add_argument('--output',type=Path,default=ROOT/'docs/dataset_48_parameter_provenance_audit_v1.md')
args=ap.parse_args()
review=json.loads(args.v9.read_text())
previous=json.loads((ROOT/'docs/dataset_48_parameter_candidates_v3.json').read_text())
old={o['id']:o for o in previous['objects']}
if len(review['objects'])!=48 or set(old)!={o['id'] for o in review['objects']}:
    raise ValueError('48-object list mismatch')
sources=previous['sources']
def refs(ids):
    for key in ids:
        if key not in sources:raise ValueError(f'unknown evidence {key}')
    return '、'.join(f'[{key}](dataset_48_parameter_candidates_v3.md#{key})' for key in ids)

bread={'bread_cinnamon_roll':'001','bread_braid':'003','bread_kaiser':'011','bread_sesame_ring':'005'}
soft_E_notes={'new_25':'同类 PU 海绵实验','new_26':'经验；泡沫弱类比',
              'new_27':'经验；用户按面包调整','new_28':'经验，无对应模量来源',
              'new_29':'经验，无对应模量来源','new_30':'经验；明胶弱类比',
              'new_31':'同类豆腐实验','new_32':'经验，无对应模量来源'}
other_soft={
 'new_25':'ν 按泡沫估；τ 经验', 'new_26':'ν 按泡沫类比；τ 经验',
 'new_27':'ν 借糕点 009；τ 由 6 个糕点取中位数',
 'new_28':'ν、τ 按泡沫类比，无对应物体实测',
 'new_29':'ν 按橡胶类比；τ 参考 SoftVTBench 几何体后估计',
 'new_30':'ν 按明胶类比；τ 经验',
 'new_31':'ν 按明胶类比；τ 经验',
 'new_32':'ν、τ 经验；τ 参考 SoftVTBench 几何体'}

def mass(o,b):
    m=o['mass_g'];ids=b['mass_g'].get('field_evidence_ids',[])
    grade=m['evidence_match']; tag={'A':'同款/标准参照','B':'同类或密度参照','C':'弱参照/经验'}[grade]
    if not ids:tag='v3 未列外部质量来源，经验估计'
    if o['id']=='new_22':tag='v3 未引用；原资产另有估计值，v9 未照搬'
    return f"{m['value']:g}；{tag}"+(f'：{refs(ids)}' if ids else '')
def friction(o,b):
    f=o['friction_mu']; anchor=f.get('review_anchor');ids=b['friction_mu'].get('field_evidence_ids',[])
    if anchor:return f"{f['value']:g}；[相近实验锚点]({anchor['url']})"
    return f"{f['value']:g}；经验排序"+(f'（背景：{refs(ids)}）' if ids else '')
def material(o,b):
    s=o['softness'];E=s.get('young_modulus_kPa');oid=o['id']
    if oid in bread:
        return f"E={E:g} 经验；ν={s['poisson_ratio']:g}、τ={s['deformation_tolerance_tau_pct']:g}% 借糕点 {bread[oid]}"
    if oid in soft_E_notes:
        ev=b['stiffness'].get('field_evidence_ids',[])
        more=f"（{refs(ev)}）" if ev else ''
        return f"E={E:g} {soft_E_notes[oid]}{more}；ν={s['poisson_ratio']:g}、τ={s['deformation_tolerance_tau_pct']:g}% {other_soft[oid]}"
    if E is None:return '刚体；无 E'
    ev=b['stiffness'].get('field_evidence_ids',[])
    return f"刚体；E={E:g} 仅背景"+(f'（{refs(ev)}）' if ev else '（经验）')

lines=[
'# 48 个物体参数来源审计 v1', '',
'审计日期：2026-12-15。范围为独立工作区的 v9 候选表，对照主工作区 v3 证据记录、原 16 个物体采集代码及项目现有资产记录。这里只核查记录和代码，没有逐篇重新验证资料，也没有实测。v9 并未整体接入旧模型或训练；AG 的 12 软体路径在独立工作区已有初检，实际只做过豆腐一组动态冒烟，不能称作 48 项全部通过。', '',
f"数据：[v9 JSON]({args.v9.resolve()}) · [v9 说明]({args.v9.with_suffix('.md').resolve()}) · [v3 逐项证据](dataset_48_parameter_candidates_v3.md) · [AG 初检](../outputs/risk_mvp/ag_soft_build_check_20261215/README.md)。", '',
'## 如何读表', '',
'- 质量 A/B/C 是已有记录对资料匹配程度的粗分，不是测量准确率。A 为同款或标准参照、B 为同类/密度参照、C 为较弱参照或经验；具体候选多数仍由范围中点或用户判断选择，不是将数据库质量原值直接拷贝。未列出外部来源不代表世界上不存在资料。',
'- 摩擦的 3 个锚点仅与相近实验接近，均非 XHand 接触实测；其余是人定排序或估计，括号中的文献是背景，不证明当前点值。',
'- E 单位 kPa；τ 是整体 RMS 位移占包围盒对角线的百分数，不等于永久损坏的实测阈值。36 个刚体中如有背景 E，仅供描述，不驱动变形。',
'- **48 项损伤力区间均为人为确定的情景候选**，单位 N，指单个局部接触区域；有些对象有不同工况的实验背景，但区间端点没有被验证。它与软体 τ 是两种不同判据。',
'- 当前尺寸是网格处理后的包围盒；密度按候选质量除网格体积计算。二者不是直接测得的相同物体物性。', '',
'## 48 项逐物体清单', '']
for group in dict.fromkeys(o['group'] for o in review['objects']):
    lines += [f'### {group}', '', '| 物体 | 质量 g / 资料 | 摩擦 μ / 资料 | 材料和形变容许值 | 人定损伤区间 N |', '|---|---|---|---|---|']
    for o in (o for o in review['objects'] if o['group']==group):
        b=old[o['id']]
        lo,hi=o['damage']['scenario_force_N']
        lines.append(f"| {o['name']} | {mass(o,b)} | {friction(o,b)} | {material(o,b)} | {lo:g}–{hi:g} |")
    lines.append('')
lines += [
'## 数据集资料与当前候选的差别', '',
'- **SoftVTBench**：原 16 个物体的旧软体采集曾分别将糕点 001/003/011/005 的 E、ν、ρ 借给肉桂卷、编织面包、凯撒面包、芝麻面包圈，且采样时对 E 和密度做随机扰动。旧损伤力阈值仍由项目公式生成。v9 将这四个面包的 E 统一为 **100 kPa**，不再是糕点原始 E；保留对应 ν 和 τ 的借用。杯子蛋糕 ν 借 009，τ=8.5% 是把六个糕点 τ 的中位数 8.45% 四舍五入，不是糕点 009 实测阈值。τ 是基于稳定抓取的形变统计，不是实际压坏阈值。见 [原软体采集代码](../risk_mvp/soft_collect.py) 和 [SoftVTBench 材料表](../configs/v1/softvtbench_materials.json)。',
'- **YCB**：网球、番茄汤罐、金枪鱼罐、小食品盒、马克杯等有 YCB/标准的质量参照；当前质量 57.5、350、175、95、150 g 是候选范围中点，并非均为原样本质量。泡沫块也有 YCB 质量背景，但当前 35 g 是候选值。新木块已缩放，不能直接沿用原 YCB 木块质量。其他 YCB 水果的外观来源也不能自动证明其摩擦或损伤力来自 YCB。',
'- **projectsim**：原始餐盒和文具盒 USD 有质量、摩擦、碰撞和关节。其原记录总质量约 72.3 g / 131.1 g，标注为 VLM 分件估计；文具盒静/动摩擦 0.6 / 0.45 来自材料表。v9 为 30 g / 165 g 与接触摩擦 0.56 / 0.42，不是直接照搬；餐盒外形还经过缩放。见 [资产筛查记录](dataset_48_asset_screening.md)。',
'- **文献而非数据集**：厨房海绵 E=39 kPa、豆腐 E=27 kPa 分别近似相应样本的压缩实验；物种、工况和数值实现仍未与当前模型标定。草莓、桃、苹果、猕猴桃、梨、番茄、彩椒有实物 E 背景值，但在当前 36 刚体代理下不生效。', '',
'## 优先核查', '',
'1. 先核查可能用于后续训练或评估标签的 48 个虚拟损伤力范围，以及 7 个非糕点软体的经验 τ；不要把它们称为实测破坏阈值。目前 AG 冒烟使用 τ，未使用 v9 的损伤力区间。',
'2. E 缺少对应实测依据的软体优先关注天然沐浴海绵、杯子蛋糕、小毛绒兔、橡胶鸭、大果冻、软解压球；4 种面包的 100 kPa 也是人为统一值，尽管有同类面包或 SoftVTBench 背景。厨房海绵和豆腐 E 有近似实验但未校准。',
'3. 摩擦点值需要与真实手指接触匹配；玻璃、苹果、木块有较近锚点，其他均主要靠排序/类比。旧采集的摩擦是否生效有 reset 疑点，不能把旧记录作为真实 XHand 标定。',
'4. 特别复核果冻：v9 的 68.5 g 是按约 66 cm³ 的壳状候选体网格推算，AG 现有重建仍非可靠的完整实心果冻；之前另有约 218 g 的实心诊断假设，两者不要混用。草莓 43 g 也超出早期 12–35 g 资料范围；质量 B/A 标签不是该点值已经被证实。',
'5. AG 的 `soft48.py` 当前直接把 v9 μ 传为 FEM 摩擦、手部耦合摩擦为 0.8，实际接触组合按平方根规则计算；豆腐名义 0.35 对应约 0.529。τ 作为 `broke` 判据，48 项力区间不等于当前 AG 标签。先确认实现路径，再讨论参数是否生效。',
'']
args.output.write_text('\n'.join(lines),encoding='utf-8')
counts=collections.Counter(o['mass_g']['evidence_match'] for o in review['objects'])
print('WROTE',args.output,'mass evidence',dict(counts),'missing mass sources',sum(not old[o['id']]['mass_g'].get('field_evidence_ids') for o in review['objects']))
