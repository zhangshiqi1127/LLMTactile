#!/usr/bin/env python3
"""Record the user's damage review without changing any simulator configuration."""
import copy
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
v6=json.loads((DOCS/'dataset_48_nominal_parameter_review_v6.json').read_text())
v7=copy.deepcopy(v6)
v7.update(version='nominal_parameter_review_v7',
          baseline='docs/dataset_48_nominal_parameter_review_v6.json',
          status='用户已确认当前候选；待隔离验证，未接入仿真', enabled=False)
v7['user_review']={
    'friction':'用户已认可为当前候选；未标定',
    'softness':'用户已认可当前分组与 FEM 模量候选；实际响应未验证',
    'damage':'用户确认全部区间作为当前候选；灯泡紧邻玻璃杯之前；尚非实测',
}
items={o['id']:o for o in v7['objects']}
assert len(items)==48
lamp=items['lightbulb']['damage']
lamp['previous_scenario_force_N_v6']=copy.deepcopy(lamp['scenario_force_N'])
lamp['scenario_force_N']=[10,60]
lamp['interval_midpoint_N_for_review']=35
lamp['v7_selection_reason']='用户要求紧邻玻璃杯之前；按中点定位设置，非实测，和玻璃杯区间重叠'
lamp['audit_status']='用户认可的经验场景候选，非实测或标定'
assert all(not o['enabled'] and not o['damage']['enabled'] for o in v7['objects'])
assert all(o['damage']['scenario_force_N'] and o['damage']['physical_threshold_range'] is None for o in v7['objects'])
(DOCS/'dataset_48_nominal_parameter_review_v7.json').write_text(json.dumps(v7,ensure_ascii=False,indent=2)+'\n')

doc=(DOCS/'dataset_48_nominal_parameter_review_v6.md').read_text()
doc=doc.replace('# 48 个物体：软硬参数与损伤力排序 v6', '# 48 个物体：已确认候选参数 v7',1)
start=doc.index('摩擦沿用已认可的 ')
end=doc.index('\n\n## 软硬到底有哪些参数？',start)
doc=doc[:start]+('用户已确认摩擦、软硬和损伤力作为当前候选；本版仅把灯泡损伤区间从 **6–20 N** 调为 **10–60 N**，使其按中点紧邻玻璃杯之前。摩擦沿用 [v5 完整排序](dataset_48_nominal_parameter_review_v5.md)，尺寸、质量和其余物体参数沿用 v6。**这些是未实测的仿真候选，尚未接入旧模型或训练。**')+doc[end:]
doc=doc.replace('## 损伤力：48 个区间从小到大供微调','## 损伤力：已确认的 48 个候选区间',1)
anchor='- 脆筒与粗蛋卷均设为'
idx=doc.index(anchor)
doc=doc[:idx]+('- 灯泡 **10–60 N**，玻璃杯 **15–60 N**；按中点排序灯泡紧邻玻璃杯之前。两者区间重叠，这一先后是用户认可的情景排序，不是已测出的破坏力。\n')+doc[idx:]
table_head='| 序号 | 物体 | 损伤区间 N | 中点 N（仅排序） | 损伤定义 | 本版变化与依据 |\n|---:|---|---:|---:|---|---|'
start=doc.index(table_head)+len(table_head)
end=doc.index('\n\n同一中点只表示并列',start)
def fmt(v):return f'{v:g}'
rows=[]
ordered=sorted(v7['objects'],key=lambda o:(o['damage']['interval_midpoint_N_for_review'],o['id']))
for i,o in enumerate(ordered,1):
    d=o['damage'];lo,hi=d['scenario_force_N'];tag=' △' if d.get('related_experiment') else ''
    note='由 6–20 调整为 10–60；按用户意见排在玻璃杯之前' if o['id']=='lightbulb' else '沿用 v6，用户已确认候选'
    rows.append(f"| {i} | {o['name']}{tag} | {fmt(lo)}–{fmt(hi)} | {fmt(d['interval_midpoint_N_for_review'])} | {d['criterion']} | {note} |")
doc=doc[:start]+'\n'+'\n'.join(rows)+doc[end:]
doc=doc.replace('48 个力区间均已填写，仍需后续用旧 16 物体的抓取力和滑落轨迹检查取值是否产生合理任务；','48 个力区间已作为候选确认，仍需后续用旧 16 物体的抓取力和滑落轨迹检查取值是否产生合理任务；',1)
doc=doc.replace('dataset_48_nominal_parameter_review_v6.json','dataset_48_nominal_parameter_review_v7.json')
(DOCS/'dataset_48_nominal_parameter_review_v7.md').write_text(doc)
print('Wrote v7 review: lamp 10–60 N, all other values preserved, configuration disabled.')
