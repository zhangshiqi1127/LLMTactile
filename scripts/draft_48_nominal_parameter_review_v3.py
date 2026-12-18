#!/usr/bin/env python3
"""Generate isolated 48-object parameter proposals, never simulation settings."""
import copy
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
v2 = json.loads((DOCS / 'dataset_48_nominal_parameter_review_v2.json').read_text())
v3 = copy.deepcopy(v2)
v3['version'] = 'nominal_parameter_review_v3'
v3['baseline'] = 'docs/dataset_48_nominal_parameter_review_v2.json'
v3['status'] = '独立候选，仅供审阅；未标定，未接入训练和仿真'
v3['enabled'] = False
v3['warnings'] = [
 '摩擦为指腹—物体的目标有效系数假设；不等于随意填入任一 Genesis 参数后的接触值。',
 '整体轻压组是序数；E 仅是材料输入候选，不能保证整物体按压排序。',
 '损伤力为设定单指单接触区域慢速法向力阈值的候选区间，不是实测范围。',
 '大果冻体网格体积及质量需复核；天然海绵在干态的组别和 E 极低把握。',
]

# Effective fingertip--object coefficients; values not listed remain v2.
mu_updates = {
 'glass_cup':.44, 'lightbulb':.44, 'teacup':.49,
 '005_tomato_soup_can':.42, 'new_17':.42, 'new_22':.42, 'new_23':.42,
 'bread_cinnamon_roll':.88, 'bread_braid':.88, 'bread_kaiser':.88,
 'bread_sesame_ring':.88, 'new_27':.88, 'new_14':.87, 'new_15':.87,
 'new_30':.35, 'new_31':.35,
}
fem_E = {
 'bread_cinnamon_roll':100., 'bread_braid':100., 'bread_kaiser':100., 'bread_sesame_ring':100.,
 'new_25':39., 'new_26':45., 'new_27':42.5, 'new_28':30., 'new_29':100.,
 'new_30':35., 'new_31':27., 'new_32':35.,
}
# Exploratory interval and explicit damage criterion (single contact, not measured).
# Brittle, thin, or hollow structures are not ranked as bulk materials.
damage = {
 '012_strawberry':((3,12),'表皮明显压伤'), '015_peach':((4,20),'表皮明显压伤'),
 '014_lemon':((10,35),'明显压伤或破皮'), '018_plum':((4,16),'明显压伤或破皮'),
 'paper_cup':((1,6),'不可恢复折痕'), 'glass_cup':((15,60),'杯壁开裂'),
 'teacup':((20,80),'杯壁开裂或明显缺口'), 'lightbulb':((3,15),'薄玻璃破裂'),
 '056_tennis_ball':((30,100),'破裂或不可恢复损坏'), '061_foam_brick':((20,80),'撕裂或明显永久压痕'),
 '005_tomato_soup_can':((40,120),'罐体明显凹陷'), 'goose_egg_lying':((20,100),'蛋壳破裂'),
 'bread_cinnamon_roll':((3,12),'明显不可恢复压坏'), 'bread_braid':((3,12),'明显不可恢复压坏'),
 'bread_kaiser':((3,12),'明显不可恢复压坏'), 'bread_sesame_ring':((3,12),'明显不可恢复压坏'),
 'new_01':((5,20),'明显压伤'), 'new_02':((12,50),'明显压伤或破皮'),
 'new_03':((10,40),'明显不可恢复损伤'), 'new_04':((5,20),'明显压伤'),
 'new_05':((8,35),'明显压伤'), 'new_06':((5,20),'明显压烂或破皮'),
 'new_07':((8,35),'明显不可恢复压痕'), 'new_08':((6,25),'裂开或不可恢复压瘪'),
 'new_09':((2,12),'不可恢复折痕'), 'new_10':((3,18),'不可恢复屈曲'),
 'new_11':((2,10),'不可恢复压瘪'), 'new_12':((3,15),'不可恢复折痕'),
 'new_13':((1,8),'不可恢复折痕'), 'new_14':((.5,5),'蛋卷首次断裂'),
 'new_15':((.5,6),'脆筒首次开裂'), 'new_16':((4,25),'破裂或不可恢复屈曲'),
 'new_17':((40,120),'罐体明显凹陷'), 'new_18':((8,35),'显著压坏'),
 'new_19':((40,120),'明显永久压痕或破坏'), 'new_20':((20,70),'裂开或明显永久变形'),
 'new_21':((15,60),'明显压坏'), 'new_22':((20,70),'薄金属壁明显凹陷'),
 'new_23':((40,120),'金属杯体明显凹陷'), 'new_24':((15,60),'明显永久形变'),
 'new_25':((10,45),'撕裂或显著不可恢复压痕'), 'new_26':((8,40),'撕裂或明显不可恢复损坏'),
 'new_27':((2,10),'明显压坏'), 'new_28':((15,60),'撕裂或明显永久变形'),
 'new_29':((15,80),'撕裂或明显永久变形'), 'new_30':((1,8),'明显破裂'),
 'new_31':((.5,8),'明显碎裂'), 'new_32':((15,70),'破裂或明显永久变形'),
}
objects = v3['objects']
ids = {o['id'] for o in objects}
assert len(ids) == 48 and set(damage) == ids and set(fem_E) <= ids and set(mu_updates) <= ids
for o in objects:
    ident = o['id']
    f = o['friction_mu']
    f['previous_value_v2'] = f['value']
    if ident in mu_updates:
        f['value'] = mu_updates[ident]
        f['reason'] = '用户材质与表面状态排序下的有效接触系数候选；非 XHand 实测'
        f['relatively_supported'] = ident == 'glass_cup'
        f['evidence_match'] = '相近硅胶—玻璃实验参考；非 XHand 实测' if ident == 'glass_cup' else '用户定性判断与经验点值；非实测'
    if ident == 'new_23': f['surface_assumption'] = '光滑金属杯表面（可能带涂层）'
    if ident in ('new_30','new_31'): f['surface_assumption'] = '湿润表面；低摩擦假设，液膜状态待核'
    f['outside_v3_range'] = not f['prior_range'][0] <= f['value'] <= f['prior_range'][1]

    s = o['softness']
    if ident == 'new_26':
        s['whole_object_subjective_score_1_9'] = 5
        s['status'] = '干燥天然海绵暂放 5 组；经验推测，待确认；湿润时可能更软'
        s['includes_user_pairwise_judgment'] = False
    if ident in fem_E:
        s['previous_young_modulus_kPa_v2'] = s['young_modulus_kPa']
        s['young_modulus_kPa'] = fem_E[ident]
        s['young_modulus_reason'] = '独立 FEM 初始候选；不是实测，整物体响应还取决于几何及求解条件'
        if fem_E[ident] != s['previous_young_modulus_kPa_v2']:
            s['relatively_supported_E'] = False
            s['young_modulus_evidence_match'] = 'C：经验或排序候选，非对应实物标定'
        elif s['relatively_supported_E']:
            s['young_modulus_reason'] += '；相近材料实验可作背景，但非本物体实测'
    d = o['damage']
    previous = copy.deepcopy(d)
    interval, criterion = damage[ident]
    d['previous_scenario_force_N_v2'] = previous['scenario_force_N']
    d['scenario_force_N'] = list(interval)
    d['interval_midpoint_N_for_review'] = sum(interval)/2
    d['criterion'] = criterion
    d['physical_threshold_range'] = None
    d['evidence_match'] = 'C：合成场景候选，非 XHand 实测'
    d['reason'] = '按结构、失效方式及用户类别排序构造的单接触区域力阈值候选，非物理测量区间；未接入'
    d['source_keys'] = previous['source_keys']
    d['enabled'] = False
    if ident == 'new_15':
        d['is_previously_retracted_cone_placeholder'] = True
        d['reason'] += '；与先前撤回的 0.5–6 N 占位数相同，首次裂纹物理阈值仍未知，未恢复为物理证据。'

json_path = DOCS/'dataset_48_nominal_parameter_review_v3.json'
json_path.write_text(json.dumps(v3,ensure_ascii=False,indent=2)+'\n')

lines = [
'# 48 个物体：摩擦、软硬与损伤力具体候选 v3', '',
'独立审阅草案，**未启用、未接入仿真或旧模型**。尺寸和质量沿用 v2；大果冻质量 68.5 g 因体网格体积异常仍待核。所有数值均为初始候选，不是对应物体与 XHand 的实测值。', '',
'## 本轮选择', '',
'- 接触假设为同一软指腹，除果冻、豆腐外表面干燥。光滑金属 0.42 略低于玻璃 0.44；马克杯按金属杯设定。0.42 是按用户判断相对 0.44 调出的经验候选，不是新的金属实测锚点。',
'- 光滑水果、蔬菜大致 0.72–0.85；干燥蛋卷、脆筒 0.87，面包、蛋糕 0.88。粗糙不必然使摩擦增大，这是待验证的经验排序。[硅胶指尖纹理研究](https://link.springer.com/article/10.1007/s00170-025-16625-1)表明配方与工况会影响结果。',
'- 湿润果冻和豆腐均为 0.35，体现湿滑假设，不是实测；水膜、表面纹理和软指腹可能改变结果。[湿表面抓取研究](https://static1.squarespace.com/static/64f910705650d1548fea252d/t/653462553b37ac68e410a273/1697931865187/2022a_Sandoval_IEEE%2BRobotic.pdf)讨论了润滑对抓取摩擦的影响。',
'- 之前番茄—指定硅胶静摩擦约 1.41、桃—硅胶约 1.044–1.328 的实验仍与本表较低的 0.78、0.82 候选不同；实验对象与接触条件不同，不能把本表点值标为实测。见 [v3 证据表](dataset_48_parameter_candidates_v3.md)。',
'- 松软度沿用用户的分组，组号越大越容易轻压变形；天然沐浴海绵假设干燥，暂放 5 组，置信度低。它是一种洗澡用多孔天然海绵，干时较硬、浸湿后变软，[参考](https://shop.compacind.com/articles/care-instructions-natural-bath-sponge.htm)；当前质量也按干态候选保留。',
'- 四种面包先统一 E=100 kPa；果冻 E=35 kPa、豆腐 E=27 kPa，以回应面包手感接近、果冻稍硬的方向。数值只是材料初值：几何、加载位置、泊松比、网格和求解器仍可能使实际整体响应不同；此前面包块的 8–18 kPa 实验与模拟设定的差异，仍见 [证据核对](dataset_48_parameter_audit_v3.md)。',
'- 除 12 个可形变物体外，其他对象的组号是整体手感目标。现有刚体、薄壁对象不能靠单个 E 表达可压缩程度：E 背景数值不生效，标“—”的不臆造 E；应在未来选择合适的物理结构后测试。', '',
'## 损伤力怎么读', '',
'F 为慢速抓取下**单个手指一个接触区域的法向力阈值候选区间**；这是供将来采样阈值的合成假设，不是已测的破坏区间，也不是整只手合力。各行保留不同损伤定义。具体采样分布、保持时间、与旧实现的映射均尚未确定。', '',
'排序大体遵照金属、木头/陶瓷、厚玻璃、普通塑料、果蔬、面包/豆腐、脆卷逐渐易损，但壁厚、形状与判损类型会打乱绝对顺序：薄纸杯和空塑料杯可能比苹果更早留下折痕；薄金属盒也可能先于厚木块凹陷；灯泡是薄玻璃，不按厚玻璃处理。不同判据的区间重叠是有意保留的。', '',
'鹅蛋平板破裂、草莓压伤有同类实验背景，但不等同 XHand 指腹阈值。脆筒 0.5–6 N 与先前撤回的占位值相同：这里仅为用户希望比较的**极低把握合成场景**，真实首次开裂力仍待定，不能当作物理阈值或已恢复证据；相关脆筒论文测到的压缩峰值并不等于首次裂纹力。[脆筒证据](dataset_48_parameter_audit_v3.md)。不为了让方法看起来有效而人为压低阈值。', '',
'## 每个物体的候选', '',
'μ 是指腹—物体目标有效摩擦；按压组为用户判断（组内不排序）；E 单位 kPa，“FEM”表示候选输入，“背景”表示当前刚体不生效；F 单位 N，均为低把握合成假设，不是实测。★ 为相近物体或材料实验背景，非该点值实测。', '',
'| 物体 | 质量 g | μ | 按压组 | E kPa | 损伤 F N | 候选损伤定义 |',
'|---|---:|---:|---:|---:|---:|---|',
]
for o in objects:
    f=o['friction_mu']; s=o['softness']; d=o['damage']; e=s['young_modulus_kPa']
    e_str='—' if e is None else f"{e:g}"+(' FEM' if o['id'] in fem_E else ' 背景')+(' ★' if s['relatively_supported_E'] else '')
    mu=f"{f['value']:g}"+(' ★' if f['relatively_supported'] else '')
    force=f"{d['scenario_force_N'][0]:g}–{d['scenario_force_N'][1]:g}"+(' †' if o['id']=='new_15' else '')
    mass=f"{o['mass_g']['value']:g}"+(' 待核' if o['id']=='new_30' else '')
    group=str(s['whole_object_subjective_score_1_9'])+(' 暂定' if o['id']=='new_26' else '')
    lines.append(f"| {o['name']} | {mass} | {mu} | {group} | {e_str} | {force} | {d['criterion']} |")
lines.extend(['', '† 脆筒为已撤回的历史占位重新列作纯场景假设，真实首次裂纹阈值未知。', '', '## 摩擦排序', '', '同值内不排序；接近的数值差异不意味着能可靠区分。', ''])
ordered=defaultdict(list)
for o in objects: ordered[o['friction_mu']['value']].append(o['name'])
for mu,names in sorted(ordered.items()): lines.append(f"- **{mu:g}**：{'、'.join(names)}")
lines.extend(['', '## 接入前需要验证', '',
'1. 用统一接触条件检查 12 个 FEM 物体的力—位移，特别是果冻/豆腐、四个面包、干态天然海绵；对于刚体和薄壳，先决定是否需要有物理变形。',
'   橡胶鸭的 E=100 kPa 只是均匀实体近似，中空鸭子的壳体弯曲不能由它可靠表达；若真实参考物是 PVC 而非橡胶，摩擦也须复核。',
'2. 摩擦表是目标接触对系数，不能直接当成所有 Genesis 材料字段。旧刚体路径以接触两侧摩擦的较大值为准，旧软体路径使用几何均值；实际参数映射及与桌面的接触要单独核对。见 [接触参数审计](dataset_48_parameter_evidence_v2.md)。',
'3. 在隔离场景中对比旧 16 个物体的抓稳/滑落与力分布，并核对单指法向力及损伤实现，之后再决定采样方式和是否切换。', '',
'[机器可读草案](dataset_48_nominal_parameter_review_v3.json)保留 v2 值及损伤历史；所有对象和损伤项均禁用。'])
(DOCS/'dataset_48_nominal_parameter_review_v3.md').write_text('\n'.join(lines)+'\n')
print(f'Wrote v3 review for {len(objects)} objects (disabled).')
