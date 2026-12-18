#!/usr/bin/env python3
"""Create a disabled review draft; never write runtime configuration."""
import copy
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
source = json.loads((DOCS / 'dataset_48_nominal_parameter_review_v1.json').read_text())
draft = copy.deepcopy(source)
draft['version'] = 'nominal_parameter_review_v2'
draft['status'] = '用户审阅稿，未接入仿真或训练'
draft['enabled'] = False
draft['warnings'] = [
    '所有摩擦值均为特定假设条件下的候选，不是 XHand 实测值。',
    '主观按压组是整体响应排序，不是 Young 模量或材料实测。',
    '损伤字段完整保留 v1，未重新审阅；果冻质量待核实。',
    '三项质量和当前几何尺寸经用户接受作为暂定值。',
]

# value, surface assumption; references and original evidence stay in v1.
friction = {
 '012_strawberry':(.76,'水果表皮（草莓）'), '015_peach':(.82,'水果绒皮（桃）'),
 '014_lemon':(.73,'水果表皮（柠檬）'), '018_plum':(.76,'水果表皮（李子）'),
 'paper_cup':(.63,'纸杯表面，可能覆膜'), 'glass_cup':(.44,'光滑玻璃'),
 'teacup':(.49,'光滑陶瓷釉面'), 'lightbulb':(.46,'光滑玻璃'),
 '056_tennis_ball':(.84,'网球绒面'), '061_foam_brick':(.84,'干燥泡沫表面'),
 '005_tomato_soup_can':(.45,'光滑金属罐表面'), 'goose_egg_lying':(.55,'干燥蛋壳'),
 'bread_cinnamon_roll':(.73,'面包表面'), 'bread_braid':(.73,'面包表面'),
 'bread_kaiser':(.73,'面包表面'), 'bread_sesame_ring':(.73,'面包表面'),
 'new_01':(.85,'香蕉皮'), 'new_02':(.80,'苹果皮'), 'new_03':(.76,'橙皮'),
 'new_04':(.78,'猕猴桃绒皮'), 'new_05':(.76,'梨皮'), 'new_06':(.78,'番茄表皮'),
 'new_07':(.72,'茄子表皮'), 'new_08':(.72,'彩椒表皮'),
 'new_09':(.64,'薄纸盒表面，可能覆膜'), 'new_10':(.65,'纸筒表面'),
 'new_11':(.55,'空薄塑料瓶表面'), 'new_12':(.56,'薄塑料餐盒表面'),
 'new_13':(.54,'薄塑料杯表面'), 'new_14':(.67,'粗蛋卷烘焙表面'),
 'new_15':(.67,'脆筒烘焙表面'), 'new_16':(.57,'薄壁塑料花盆表面'),
 'new_17':(.45,'光滑金属罐表面'), 'new_18':(.62,'小食品盒表面，可能覆膜'),
 'new_19':(.80,'干燥木材表面'), 'new_20':(.58,'硬塑料玩具表面'),
 'new_21':(.57,'洗护瓶塑料表面'), 'new_22':(.47,'金属文具盒表面'),
 'new_23':(.49,'假设光滑陶瓷或搪瓷釉面，杯身材质待核'),
 'new_24':(.58,'假设硬塑料笔筒表面，材质待核'),
 'new_25':(.87,'干燥厨房海绵表面'), 'new_26':(.85,'假设干燥天然海绵表面'),
 'new_27':(.73,'杯子蛋糕烘焙表面'), 'new_28':(.88,'干燥毛绒织物表面'),
 'new_29':(.95,'假设橡胶质软鸭表面，实际可能是 PVC，待核'),
 'new_30':(.55,'果冻湿润表面，待核'), 'new_31':(.57,'豆腐湿润表面，待核'),
 'new_32':(.90,'假设干燥软泡沫解压球表面，材质待核'),
}
groups = {
 1:'glass_cup teacup lightbulb 005_tomato_soup_can goose_egg_lying new_14 new_15 new_17 new_19 new_23 new_22 new_24',
 2:'new_21 new_20',
 3:'014_lemon new_02 new_03 new_05 new_07 056_tennis_ball',
 4:'015_peach new_04 new_08 new_18',
 5:'new_10 paper_cup new_01 new_09 new_16 018_plum new_06 new_12 new_13 new_11 new_30',
 6:'new_31 bread_kaiser bread_sesame_ring bread_cinnamon_roll bread_braid new_27 new_29 012_strawberry 061_foam_brick',
 8:'new_32 new_25 new_28',
}
group_for = {}
for group, ids in groups.items():
    for item_id in ids.split():
        assert item_id not in group_for
        group_for[item_id] = group
mass = {'012_strawberry':43.0, '015_peach':117.0, 'goose_egg_lying':135.0}
ids = {o['id'] for o in draft['objects']}
assert len(ids) == 48 and set(friction) == ids
assert set(group_for) == ids - {'new_26'}

for o in draft['objects']:
    item_id = o['id']
    f = o['friction_mu']
    f['previous_value_v1'] = f['value']
    f['previous_reason_v1'] = f['reason']
    f['value'], f['surface_assumption'] = friction[item_id]
    f['reason'] = '按假定接触表面分组的经验候选；仍需同条件验证'
    f['relatively_supported'] = item_id in {'glass_cup','005_tomato_soup_can','new_17','new_02','new_19'}
    f['evidence_match'] = '近似实验锚点，非 XHand 实测' if f['relatively_supported'] else '经验排序，非实测'
    f['outside_v3_range'] = not (f['prior_range'][0] <= f['value'] <= f['prior_range'][1])
    if item_id in {'new_06', '015_peach'}:
        f['evidence_caution'] = ('新点值与已有相近物体—硅胶实验数值不一致；实验工况和材料不同，不能直接认定该点已被实验支持。')
    s = o['softness']
    s['previous_subjective_score_v1'] = s['whole_object_subjective_score_1_9']
    s['whole_object_subjective_score_1_9'] = group_for.get(item_id)
    s['status'] = '用户给出的轻压整体变形分组；仅作排序，组内不排序，不是材料模量'
    s['includes_user_pairwise_judgment'] = item_id in group_for
    if item_id == 'new_26':
        s['status'] = '用户不熟悉该物体，整体按压组待定；保留原模量候选'
    if item_id in mass:
        m = o['mass_g']
        m['previous_value_v1'] = m['value']
        m['value'] = mass[item_id]
        m['choice'] = '用户确认的尺寸与体积对应质量候选，非实测'
        m['outside_v1_prior_range'] = not (m['prior_range'][0] <= m['value'] <= m['prior_range'][1])

json_path = DOCS / 'dataset_48_nominal_parameter_review_v2.json'
json_path.write_text(json.dumps(draft, ensure_ascii=False, indent=2) + '\n')

lines = [
'# 48 个物体：材质摩擦与按压分组（v2 审阅稿）', '',
'独立草案，**没有接入仿真、旧 16 个物体或旧模型**。所有尺寸与 v1 相同，用户同意暂用，包括较小的四个面包。质量仅修改草莓 23.5→43 g、桃子 135→117 g、鹅蛋 170→135 g；草莓超出原先 12–35 g 候选范围，因其当前模型偏大而按尺寸重新估计，并非称重值。果冻质量 68.5 g 仍待核实几何体积。', '',
'## 摩擦是怎么来的', '',
'v1 多数取 v3 各自范围中点；苹果、玻璃、金属、桃子、番茄等部分参考不同实验及用户比较。特别是桃子 1.15、番茄 1.20 参考不同物体—硅胶实验，不是 XHand 实测，也不能据此严格跨物体比较。', '',
'v2 假设大多数表面干净干燥、软指腹与目标表面接触，果冻和豆腐假设表面湿润。先按接触表面大致分组，再结合用户判断选点。光滑玻璃 0.44、金属罐 0.45 保留为参考锚点；苹果与木块也有近似材料实验参考。★ 仅标记近似实验参考，不能理解为 XHand 的已知摩擦系数。其余为经验候选，组内 0.01–0.05 的差异尤其不代表已测出真实顺序。', '',
'同一材料的摩擦还受表面涂层、湿度、材料配方、接触载荷和滑动速度影响；光滑金属、玻璃并非在任何软指腹下都必然低摩擦。桃子新值 0.82 和番茄 0.78 是排序假设：相关实验分别报告更高的桃—硅胶约 1.044–1.328、番茄—特定硅胶静摩擦约 1.41，二者材料和工况不同，不能将那些测量直接当成 XHand 值，也不能说本次低值已被实验验证。具体来源见 [v3 证据表](dataset_48_parameter_candidates_v3.md) 和 [番茄实验论文](https://ijabe.org/index.php/ijabe/article/download/6672/pdf/24399)。', '',
'橡胶鸭的 0.95 建立在接触表面确为橡胶的假设上；若实际为 PVC，需重审。马克杯暂按光滑陶瓷或搪瓷外表面取值，v1 质量参考的是较轻的金属杯；本体若选陶瓷，150 g 是否合适需要与实际杯壁厚度共同复核。仅凭外观不能确定材质。', '',
'### 接触表面的候选分组', '',
'| 表面 | 本版候选 μ | 说明 |',
'|---|---|---|',
'| 光滑玻璃、金属、釉面 | 0.44–0.49 | 玻璃和金属罐保留近似参考锚点 |',
'| 塑料、蛋壳 | 0.54–0.58 | 依赖塑料配方、表面纹理 |',
'| 纸和纸盒 | 0.62–0.65 | 纸杯或纸盒可能有覆膜 |',
'| 蛋卷、脆筒、面包、蛋糕 | 0.67–0.73 | 干燥烘焙表面的经验候选 |',
'| 水果、蔬菜表皮 | 0.72–0.85 | 假设日常新鲜表皮；番茄、桃的实验冲突见上文 |',
'| 干燥泡沫、绒面、毛绒 | 0.84–0.90 | 面料、孔隙和使用状态变化大 |',
'| 假设橡胶表面的鸭子 | 0.95 | 若材质不是橡胶需重审 |',
'| 湿润果冻、豆腐 | 0.55–0.57 | 与上面的干燥表面条件不同 |',
'| 木块 | 0.80 | 同类实验参考，受材种及纹理影响 |', '',
'## 按用户意见记录的整体按压分组', '',
'数字越大表示轻压时整体更易出现明显变形，组内不排序。沿用用户给出的组号，7 为空；天然沐浴海绵因用户不熟悉而暂不分组。蛋卷、脆筒属于轻压下不易明显变形，不意味着不容易断裂。', '',
]
byid = {o['id']:o for o in draft['objects']}
for g, names in groups.items():
    lines.append(f"- **{g} 组**：" + '、'.join(byid[i]['name'] for i in names.split()) + '。')
lines.extend([
'- **待定**：天然沐浴海绵。', '',
'组号是直觉排序，既不是杨氏模量，也不自动改变仿真：大果冻被排在豆腐前面，四个面包排在同组；但 v1 的 FEM 候选 E 仍原样保留（果冻 21.5、豆腐 27 kPa；四个面包 70–175 kPa）。它们未必产生上述实际按压顺序，后续需要统一接触条件检查并据结果调整。用户未提出更改这些 E，本版不擅自修改。', '',
'## 48 个物体一览', '',
'质量单位 g，μ 无量纲；★ 为相近实验参考，不是实测；按压组是用户判断。各项当前尺寸见 [尺寸与质量检查](dataset_48_size_mass_review_v1.md)，其中的三项旧质量以本表为准。', '',
'| 物体 | 表面假设 | 摩擦 μ：v1 → v2 | 按压组 | 质量 g |',
'|---|---|---:|---:|---:|',
])
for o in draft['objects']:
    f = o['friction_mu']; m = o['mass_g']; s = o['softness']
    label = '★' if f['relatively_supported'] else ''
    grp = s['whole_object_subjective_score_1_9']
    note = '（待核）' if o['id'] == 'new_30' else ''
    lines.append(f"| {o['name']} | {f['surface_assumption']} | {f['previous_value_v1']:g} → {f['value']:g}{label} | {grp if grp is not None else '待定'} | {m['value']:g}{note} |")
lines.extend(['', '## 摩擦候选从小到大', '', '同值不排序；数值差距很小时不要过度解读。', ''])
vals = defaultdict(list)
for o in draft['objects']:
    vals[o['friction_mu']['value']].append(o['name'] + (' ★' if o['friction_mu']['relatively_supported'] else ''))
for value, names in sorted(vals.items()):
    lines.append(f"- **{value:g}**：{'、'.join(names)}")
lines.extend(['', '损伤力本轮不审阅、不修改；历史字段保留在 [v2 JSON](dataset_48_nominal_parameter_review_v2.json)，也可查 [v1 审阅稿](dataset_48_nominal_parameter_review_v1.md)。所有条目均为 disabled；本版不改变实际仿真配置。', ''])
(DOCS / 'dataset_48_nominal_parameter_review_v2.md').write_text('\n'.join(lines))
print(f'Wrote {json_path} and v2 markdown; {len(ids)} objects')
