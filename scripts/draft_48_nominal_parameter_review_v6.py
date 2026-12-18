#!/usr/bin/env python3
"""Create a standalone review with all 48 user-requested damage priors."""
import copy
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
old=json.loads((DOCS/'dataset_48_nominal_parameter_review_v5.json').read_text())
out=copy.deepcopy(old)
out.update(version='nominal_parameter_review_v6',
           baseline='docs/dataset_48_nominal_parameter_review_v5.json',
           status='独立参数审阅稿：48 个力区间均为用户要求的候选，未接入仿真',enabled=False)

# All are comparative scenarios chosen by judgment, not measurements. The cone
# deliberately follows the user's instruction; its real threshold is unknown.
overrides={
 'new_15':([.5,5], '依用户要求与粗蛋卷相同；旧脆筒物理占位已撤回，此处仅是新情景假设'),
 'lightbulb':([6,20], '假设薄玻璃壳开裂；型号、壁厚和受力部位未定，极低把握'),
 '056_tennis_ball':([40,100], '假设局部破裂或不可恢复破损；压缩可恢复，范围非实测'),
 '061_foam_brick':([30,100], '假设严重永久压痕或撕裂；与普通可恢复压缩区分'),
 'new_25':([30,90], '假设撕裂或严重永久压痕；非普通可恢复压缩'),
 'new_26':([25,80], '假设干态下撕裂或严重永久变形；干湿状态影响大'),
 'new_28':([60,180], '假设严重撕裂/不可恢复损坏；普通挤压应可恢复；上下限没有材料实测'),
 'new_29':([30,100], '假设壳体撕裂或严重永久变形；中空结构和 PVC/橡胶材质未知'),
 'new_32':([30,100], '假设破裂或严重永久变形，普通可恢复压缩不判损'),
 'goose_egg_lying':([15,60], '按用户要求将鹅蛋置于陶瓷和金属前；范围是情景假设，不由平板实验推得'),
 'teacup':([40,120], '按用户要求上调相对排序；假设杯壁开裂或明显缺口，壁厚和接触条件未标定'),
 'new_22':([40,120], '按用户要求上调金属文具盒相对排序；薄壁凹陷依壳厚及位置变化'),
}
for o in out['objects']:
    ident=o['id']; d=o['damage']; s=o['softness']
    d['previous_scenario_force_N_v5']=copy.deepcopy(d['scenario_force_N'])
    if ident in overrides:
        d['scenario_force_N'],d['v6_selection_reason']=copy.deepcopy(overrides[ident])
    else:
        d['v6_selection_reason']='保留上一版的经验场景候选，数值未经本接触方式验证'
    d['interval_midpoint_N_for_review']=sum(d['scenario_force_N'])/2
    d['physical_threshold_range']=None
    d['audit_status']='用户要求的有范围场景候选；非实测或最终标定'
    d['enabled']=False
    d['review_confidence']='低：范围未验证'
    if ident=='new_15':
        d['is_previously_retracted_cone_placeholder']=True
        d['restored_by_user_as_heuristic']=True
    s['simulation_effect']=('12 个软体的 FEM E 候选；尚未接入'
        if o['group']=='柔软可压缩' else '当前为刚体，整体按压组及背景 E 不会使其形变')

objs=out['objects']; byid={o['id']:o for o in objs}
assert len(objs)==len(byid)==48 and set(overrides)<=byid.keys()
assert all(o['damage']['scenario_force_N'] and not o['damage']['enabled'] and not o['enabled'] for o in objs)
out['warnings']=[
 '48 个损伤范围全部为经验场景候选，不是对应实物或 XHand 的测量破坏力。',
 '软硬的整体按压组是顺序标签，只有 12 个软体含拟议 FEM 模量，其他当前刚体不发生材料形变。',
 '脆筒范围依据用户指定粗蛋卷类比，原已撤回物理占位不能视为重新验证。',
 '鹅蛋用户排序导致的新范围不同于平板短轴破裂均值；接触条件不同但不能据此声称拟合了该实验。',
]
(DOCS/'dataset_48_nominal_parameter_review_v6.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')

def fmt(x):return f'{x:g}'
def rng(v):return '–'.join(fmt(x) for x in v)
lines=[
'# 48 个物体：软硬参数与损伤力排序 v6', '',
'摩擦沿用已认可的 [v5 完整排序](dataset_48_nominal_parameter_review_v5.md)，软硬分组与材料候选保持不变。本版按要求为 **48 个物体都给出有限损伤力区间**；所有数值是未实测的经验场景设定，当前仅供继续审阅，未接入旧模型、仿真或训练。尺寸与质量不变。', '',
'## 软硬到底有哪些参数？', '',
'此前的 1、2、3……组只是“轻压整体容易变形程度”的**排序标签，并不是仿真输入**。当前只有 12 个柔软可压缩物体有具体的 FEM 杨氏模量 E 候选（下表的 FEM 列，单位 kPa）；进入仿真还要指定泊松比、密度和网格等，现阶段并未统一完成配置或标定。', '',
'其余 36 个物体当前以刚体代理：一些水果和泡沫块附有 E 背景值，但**不会驱动这些刚体变形**；其他对象未设 E。尤其纸杯、薄塑料瓶、网球等的按压组目前并不意味着它们能在仿真里压瘪。想真实表现形变，需要后续选可变形体/薄壳或其他适当模型并做接触验证，不能仅给刚体填一个 E。', '',
'E 是材料候选，按压分组体现整件物体手感，二者受几何、结构、接触等影响，数值顺序不保证相同。★ 表示相近材料样本有实验可参考，不是当前物体的实测。', '',
'| 物体 | 按压组 | E 候选 kPa | 在当前建模中的角色 |', '|---|---:|---:|---|',
]
for o in objs:
    s=o['softness']; E=s['young_modulus_kPa']; role=s['young_modulus_role']
    val='—' if E is None else fmt(E)+(' ★' if s['relatively_supported_E'] else '')
    label='FEM 候选，未接入' if o['group']=='柔软可压缩' else ('刚体背景，不生效' if E is not None else '刚体，无 E 候选')
    lines.append(f"| {o['name']} | {s['whole_object_subjective_score_1_9']} | {val} | {label} |")
lines.extend(['', '### 12 个 FEM 模量候选，从低到高', ''])
g=defaultdict(list)
for o in objs:
    if o['group']=='柔软可压缩':
        s=o['softness'];g[s['young_modulus_kPa']].append(o['name']+(' ★' if s['relatively_supported_E'] else ''))
for e,names in sorted(g.items()):lines.append(f"- **{fmt(e)} kPa**：{'、'.join(names)}")
lines.extend(['', '相近材料实验参考：[豆腐 E](https://www.nature.com/articles/s41538-024-00330-6)、[PU 海绵 E](https://www.mdpi.com/2079-4991/10/12/2365)。果冻 E=35 高于豆腐 E=27，但这不保证不同几何下果冻整体更难压；四种面包均为 100 kPa 初值，亦不保证实际响应相同。', '',
'## 损伤力：48 个区间从小到大供微调', '',
'定义：假设单根手指一个局部接触区域的慢速法向损伤阈值，单位 N；不等于整只手总力。表中按区间中点排序，**区间重叠的物体不构成可靠的物理先后，排序也不代表硬度**。未测出阈值的物体依用户要求给出经验值，所有端点均属低把握。△ 仅表示相关实验背景，不证明 XHand 指腹的区间端点。', '',
'- 脆筒与粗蛋卷均设为 **0.5–5 N**，属于用户指定的类比情景；脆筒首次裂纹并未实测，先前撤回的旧物理占位未被重新验证。',
'- 鹅蛋暂设 **15–60 N**，陶瓷茶杯与金属文具盒均设 **40–120 N**，使经验排序符合本轮意见；鹅蛋[平板短轴实验均值约 74 N](https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en)，不能把本次较低区间说成是该实验的拟合；指腹与平板的差别还未量化。薄金属凹陷和陶瓷开裂也受壁厚及接触位置影响。',
'- 毛绒兔 **60–180 N** 等较高区间是假设“撕裂或永久损坏”的经验候选，不是测得的耐力；普通可恢复挤压不按损坏。对网球也是破裂或不可恢复损坏，而不是弹性压缩；[ITF 平板变形测试](https://www.world.tennis/media/15639/2026-technical-booklet.pdf#page=16)约 95.64 N 不是破坏试验，也不能直接换成单指阈值。', '',
'| 序号 | 物体 | 损伤区间 N | 中点 N（仅排序） | 损伤定义 | 本版变化与依据 |',
'|---:|---|---:|---:|---|---|',
])
ordered=sorted(objs,key=lambda o:(o['damage']['interval_midpoint_N_for_review'],o['id']))
for i,o in enumerate(ordered,1):
    d=o['damage']; ident=o['id']; value=d['scenario_force_N']; prior=d['previous_scenario_force_N_v5']
    exp=' △' if d.get('related_experiment') else ''
    if ident in overrides:
        prev=('v5 待定（v4 '+rng(d['previous_scenario_force_N_v4'])+'）' if prior is None else 'v5 '+rng(prior))
        reason=prev+'；'+d['v6_selection_reason']
    else:reason='沿用 v5；经验假设'
    lines.append(f"| {i} | {o['name']}{exp} | {rng(value)} | {fmt(d['interval_midpoint_N_for_review'])} | {d['criterion']} | {reason} |")
lines.extend(['', '同一中点只表示并列；△ 的实验背景见 [v5 核对](dataset_48_nominal_parameter_review_v5.md)。例如 15–60 N 鹅蛋与 40–120 N 茶杯仍有重叠，因此不能宣称实验已确认两者的破裂先后。', '',
'## 状态', '',
'48 个力区间均已填写，仍需后续用旧 16 物体的抓取力和滑落轨迹检查取值是否产生合理任务；旧数据中的合成损伤标签不能直接作为实物破坏实验。果冻质量仍需核实其体网格。接触摩擦从目标接触对数值映射到刚体/FEM 参数时需分别核查。[机器可读草案](dataset_48_nominal_parameter_review_v6.json)保留历史候选，全部对象与损伤开关仍为 disabled。'])
(DOCS/'dataset_48_nominal_parameter_review_v6.md').write_text('\n'.join(lines)+'\n')
print(f'Wrote v6 review: {len(objs)} objects; {len(overrides)} revised force ranges.')
