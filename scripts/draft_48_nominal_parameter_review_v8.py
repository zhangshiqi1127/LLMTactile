#!/usr/bin/env python3
"""Record the user's cupcake E update without changing runtime parameters."""
import copy
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
src=json.loads((DOCS/'dataset_48_nominal_parameter_review_v7.json').read_text())
out=copy.deepcopy(src)
out.update(version='nominal_parameter_review_v8',baseline='docs/dataset_48_nominal_parameter_review_v7.json',
           status='用户确认候选，杯子蛋糕 E 调为 85 kPa；未接入仿真',enabled=False)
rows={o['id']:o for o in out['objects']}
assert len(rows)==48
s=rows['new_27']['softness']
assert s['young_modulus_kPa']==42.5
s['previous_young_modulus_kPa_v7']=s['young_modulus_kPa']
s['young_modulus_kPa']=85.0
s['young_modulus_reason']='用户希望与面包接近，在指定 80–90 kPa 区间内取 85 kPa；未经实测和仿真按压验证'
s['young_modulus_evidence_match']='经验候选，非对应实物标定'
s['relatively_supported_E']=False
out['user_review']['softness']='用户认可软硬分组，并将杯子蛋糕 E 候选调整至 85 kPa；实际响应未验证'
assert all(not o['enabled'] and not o['damage']['enabled'] for o in out['objects'])
(DOCS/'dataset_48_nominal_parameter_review_v8.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
md=(DOCS/'dataset_48_nominal_parameter_review_v7.md').read_text()
md=md.replace('# 48 个物体：已确认候选参数 v7','# 48 个物体：已确认候选参数 v8',1)
md=md.replace('用户已确认摩擦、软硬和损伤力作为当前候选；本版仅把灯泡损伤区间从 **6–20 N** 调为 **10–60 N**，使其按中点紧邻玻璃杯之前。',
              '用户已确认摩擦、软硬和损伤力作为当前候选；本版将杯子蛋糕 E 从 **42.5 kPa** 调整为 **85 kPa**。灯泡区间保持 v7 的 10–60 N。',1)
md=md.replace('| 杯子蛋糕 | 6 | 42.5 | FEM 候选，未接入 |','| 杯子蛋糕 | 6 | 85 | FEM 候选，未接入 |',1)
md=md.replace('- **42.5 kPa**：杯子蛋糕\n','',1)
md=md.replace('- **45 kPa**：天然沐浴海绵','- **45 kPa**：天然沐浴海绵',1)
needle='- **100 kPa**：'
assert needle in md and '| 杯子蛋糕 | 6 | 85 |' in md
md=md.replace(needle,'- **85 kPa**：杯子蛋糕\n'+needle,1)
md=md.replace('dataset_48_nominal_parameter_review_v7.json','dataset_48_nominal_parameter_review_v8.json')
(DOCS/'dataset_48_nominal_parameter_review_v8.md').write_text(md)
print('Wrote v8: cupcake 42.5 → 85 kPa; all runtime configuration remains disabled.')
