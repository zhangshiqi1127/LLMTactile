#!/usr/bin/env python3
"""Record user acceptance of the PRL bowl without changing the runtime."""
import copy
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
docs = root / 'docs'
baseline = json.loads((docs / 'dataset_43_candidates_v1.json').read_text())
candidate = json.loads((docs / 'dataset_44_candidates_softvt_screen_v1.json').read_text())
assert len(baseline['objects']) == 43 and len(candidate['objects']) == 44
assert candidate['objects'][:43] == baseline['objects']
result = copy.deepcopy(candidate)
bowl = result['objects'][-1]
assert bowl['id'] == 'ext_008_plastic_bowl'
bowl['name'] = '塑料碗'
bowl['selection_status'] = '用户确认加入离线数据集'
bowl['geometry']['appearance'] = {
    'source_mjcf_rgba': [0.74, 0.74, 0.74, 1.0],
    'description': '源 MuJoCo XML 指定均匀浅灰色，非彩色贴图。',
    'source': bowl['geometry']['source'],
}
bowl['damage_force_N'].update(
    value=[16, 60],
    kind='user_confirmed_experience_range',
    source='用户确认：参考玻璃杯，并将范围确定为 16–60 N',
    note='用户确认的经验候选；非塑料碗实测，接入和实体标定前需复核。',
    criterion='明显不可恢复压痕或开裂（虚拟判定）',
    enabled=False,
)
bowl['audit_decision'] = '用户确认加入和损伤范围；Genesis 和 XHand 待验证'
result['version'] = 'dataset_44_candidates_confirmed_v1'
result['status'] = '用户确认塑料碗加入及损伤范围 16–60 N；44 个离线候选，未接入运行；Genesis 和 XHand 待验证'
result['rules'] = [rule.replace('损伤力为借用的经验候选，源参数尚无 XHand 验证', '损伤力为用户确认的经验候选，源参数尚无 XHand 验证') for rule in result['rules']]
result['rules'].append('用户确认塑料碗加入 44 物体离线清单，损伤区间调整为 16–60 N；为经验值而非实测。')
assert not any(o['enabled'] for o in result['objects'])
(docs / 'dataset_44_candidates_confirmed_v1.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print('Recorded 44 objects; runtime and prior 43 records unchanged.')
