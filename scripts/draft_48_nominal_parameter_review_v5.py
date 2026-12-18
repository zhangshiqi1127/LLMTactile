#!/usr/bin/env python3
"""Record the user's accepted friction review and audit force candidates in isolation."""
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs'
src=json.loads((DOCS/'dataset_48_nominal_parameter_review_v4.json').read_text())
out=copy.deepcopy(src)
out.update(version='nominal_parameter_review_v5',
           baseline='docs/dataset_48_nominal_parameter_review_v4.json',
           enabled=False,
           status='摩擦与软硬候选用户认可，损伤力仍在审阅；不接入仿真')

# Preserve plum .76 and adjust eggplant and tomato to its level.
mu={'012_strawberry':.82, '014_lemon':.82, 'new_03':.82,
    'new_04':.82, 'new_05':.80, 'new_06':.76, 'new_07':.76}
pending={
 'lightbulb':'灯泡可能为薄玻璃或塑料罩，真实破裂阈值缺资料；不凭外观判断高于或低于面包。',
 '056_tennis_ball':'可恢复压缩不等于破坏；ITF 平板变形测试约 95.64 N，非 XHand 破坏阈值。',
 '061_foam_brick':'普通压缩通常可恢复，撕裂或永久压痕需要更具体的材料和失效定义。',
 'new_15':'先前 0.5–6 N 已撤回为物理阈值；文献压缩峰值不是首次开裂力。',
 'new_25':'普通压缩与撕裂/永久压痕不同，缺少对应失效与载荷资料。',
 'new_26':'干湿影响与撕裂/永久变形阈值缺少对应实物资料。',
 'new_28':'普通挤压大多可恢复，撕裂涉及面料、缝线及拉扯方式，旧区间没有依据。',
 'new_29':'实际可能是中空 PVC/橡胶鸭，压缩和破裂受壳厚、内部空气及漏气情况影响。',
 'new_32':'弹性压缩不等于破坏，泡沫球与液体填充球失效方式不同。',
}
for o in out['objects']:
    ident=o['id']; f=o['friction_mu']; s=o['softness']; d=o['damage']
    f['previous_value_v4']=f['value']
    if ident in mu:
        f['value']=mu[ident]
        f['reason']='按用户确认的果蔬相对排序选点；非实测'
        f['evidence_match']='用户相对判断与经验点值；非 XHand 实测'
        f['review_confidence']='经验估计'
        f['relatively_supported']=False
        f['review_anchor']=None
    f['outside_v3_range']=not f['prior_range'][0] <= f['value'] <= f['prior_range'][1]
    f['user_review_status']='已认可为本轮暂定候选，待仿真及实物验证'
    s['user_review_status']='已认可该分组及 FEM 候选，实际响应待验证'
    d['previous_scenario_force_N_v4']=copy.deepcopy(d['scenario_force_N'])
    if ident in pending:
        d['scenario_force_N']=None
        d['interval_midpoint_N_for_review']=None
        d['audit_status']='待定：旧区间不再作为当前候选'
        d['audit_reason']=pending[ident]
    else:
        d['audit_status']='暂保留 v4 场景假设，仍需核对，不是定稿'
        d['audit_reason']='缺少与该接触方式、损伤定义匹配的标定；不同区间不可仅凭中点严格排序。'
    d['physical_threshold_range']=None
    d['enabled']=False

objs=out['objects']; byid={o['id']:o for o in objs}
assert len(objs)==len(byid)==48 and set(pending)<=byid.keys()
assert all(not o['enabled'] and not o['damage']['enabled'] for o in objs)
(DOCS/'dataset_48_nominal_parameter_review_v5.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')

def fmt(x):return f'{x:g}'
def mark(o):return ' ★' if o['friction_mu']['relatively_supported'] else ''
lines=[
'# 48 个物体：摩擦与软硬暂定、损伤力复核 v5', '',
'**状态**：摩擦与软硬按用户意见暂定，仍需仿真和实物验证；损伤力尚未定稿。尺寸、质量、FEM 模量及软硬分组不变。此表是独立草案，未接入旧模型或仿真。', '',
'## 摩擦：48 个物体从低到高', '',
'本轮保持李子 0.76，番茄和茄子调为 0.76；梨调为苹果同值 0.80；柠檬、草莓、橙子、猕猴桃调为桃子同值 0.82。其余不变。★ 为相近实验参照，不代表本物体—XHand 已测。用户认可的是**当前仿真候选**，不是对真实物性的确认。', '',
'| 序号 | 物体 | μ | v4→v5 |', '|---:|---|---:|---|',
]
for i,o in enumerate(sorted(objs,key=lambda x:(x['friction_mu']['value'],x['id'])),1):
    f=o['friction_mu']; old=f['previous_value_v4']; new=f['value']
    change='—' if old==new else f'{fmt(old)} → {fmt(new)}'
    lines.append(f"| {i} | {o['name']} | {fmt(new)}{mark(o)} | {change} |")
lines.extend(['', '同值并列，序号仅用于定位；桃—硅胶和番茄—硅胶的其他实验报告了更高的值，样品和工况不同，不能将本表误认作实验结论，详见 [证据表](dataset_48_parameter_candidates_v3.md)。', '',
'## 软硬：整体按压分组（沿用 v4）', '',
'组号大表示轻压更容易变形；组内不强行排序。12 个软体括号内为 FEM E 候选（kPa），▲ 仅表示粗分组较有把握；自然海绵是干态假设。当前刚体的分组不会自动使其在仿真中变形。', ''])
groups=defaultdict(list)
for o in objs:groups[o['softness']['whole_object_subjective_score_1_9']].append(o)
for k,rows in sorted(groups.items()):
    names=[]
    for o in rows:
        s=o['softness']; suffix=' ▲' if s['coarse_order_review_confidence']=='粗分组较有把握' else ''
        if o['group']=='柔软可压缩': suffix+=f"（E={fmt(s['young_modulus_kPa'])} kPa）"
        if o['id']=='new_26':suffix+='（干态）'
        names.append(o['name']+suffix)
    lines.append(f"- **{k} 组**：{'、'.join(names)}。")
lines.extend(['', '## 损伤力复核：不能把硬度、可恢复压缩与破坏力混为一谈', '',
'此前表格把不同失效（压伤、折痕、裂开和撕裂）按区间中点混排，容易误读为统一的硬度或真实破坏力顺序，这是表格设计问题。下面保留每个物体的状态和供参考的区间，但**不是最终强度排序**。区间仍以单指单接触区域的慢速法向力为假设，所有端点都未经该场景验证。', '',
'- **灯泡与面包**：灯泡是壳体开裂，面包是不可恢复压坏，旧区间相近不证明二者强度相同。灯泡是玻璃还是塑料罩、壁厚与接触位置均未确定；旧 3–15 N 暂撤，真实范围待核。',
'- **小毛绒兔**：普通挤压通常会恢复，旧 15–60 N 没有面料、缝线、载荷及失效证据；暂不设置有限损伤区间。与“任何力都不会损坏”不同。',
'- **鹅蛋与陶瓷**：鹅蛋横放区间 20–100 N 和茶杯 20–80 N 高度重叠；不能凭中点说谁更硬或谁必然更难损坏。鹅蛋研究的平板短轴破裂均值约 74 N，长轴约 105 N；与手指压陶瓷杯的接触条件和结构不同。[鹅蛋实验](https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en)',
'- **网球与陶瓷**：网球柔软、易产生可恢复形变，不代表容易压破。ITF 的平板变形测试总载荷约 95.64 N（含预载），但不是破坏测试，也不能直接换算单指阈值。旧 30–100 N 不足以支持网球的破裂范围，暂撤。[ITF 测试方法](https://www.world.tennis/media/15639/2026-technical-booklet.pdf#page=16)',
'- **进一步发现**：泡沫块、海绵、软球和橡胶鸭的普通压缩可恢复，旧区间没有对应的撕裂或不可恢复损伤证据；脆筒旧 0.5–6 N 此前已撤回为物理阈值。这些都暂不设有效区间。薄金属盒、薄塑料杯、纸杯即使材料不同，也可能因壁薄先出现永久凹折。', '',
'### 暂保留的历史候选（按中点排列，仅用于定位）', '',
'以下数值均为 v4 的**未标定合成场景区间**，仅供下一轮微调；中点不是物理排序，重叠区间不能排定先后。△ 是同类实验背景，不验证区间端点。具体采样规则尚未确定。', '',
'| 序号 | 物体 | 区间 N | 中点 N | 损伤定义 | 依据 |', '|---:|---|---:|---:|---|---|'])
available=[o for o in objs if o['damage']['scenario_force_N'] is not None]
available.sort(key=lambda o:(sum(o['damage']['scenario_force_N'])/2,o['id']))
for i,o in enumerate(available,1):
    d=o['damage']; r=d['scenario_force_N']; experimental=d.get('related_experiment')
    ref='△ 同类实验，条件不同' if experimental else '低：经验假设'
    lines.append(f"| {i} | {o['name']} | {fmt(r[0])}–{fmt(r[1])} | {fmt(sum(r)/2)} | {d['criterion']} | {ref} |")
lines.extend(['', '### 暂撤销旧区间、保留为待定的物体', '',
'这些历史区间列在这里方便核对，但**不是新的有效阈值**；并非断言正常抓取一定不会损坏。', '',
'| 物体 | v4 旧区间 N | 暂定处理原因 |', '|---|---:|---|'])
for ident,reason in pending.items():
    o=byid[ident]; r=o['damage']['previous_scenario_force_N_v4']
    lines.append(f"| {o['name']} | {fmt(r[0])}–{fmt(r[1])} | {reason} |")
lines.extend(['', '△ 实验背景：[草莓压伤](https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf)、[苹果样块压缩](https://www.mdpi.com/2077-0472/12/11/1802)、[鹅蛋平板破裂](https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en)。脆筒文献测量的是不同工况的压缩峰值，不能代替首次裂纹力，见 [v3 核对](dataset_48_parameter_audit_v3.md)。', '',
'旧 16 物体的仿真抓稳、滑落轨迹可用于检查本手的力和摩擦行为；它们的历史损伤标签主要是合成阈值，不能当成对应实物的真实破坏力。未来需要明确有限阈值、仅评估滑落/可恢复变形、或无法确定三种状态，再结合统一接触条件和真实对应物逐项审定。', '',
'[机器可读草案](dataset_48_nominal_parameter_review_v5.json)保留旧区间、明确待定项，所有对象和损伤项仍为 disabled。果冻质量仍待核实体网格。'])
(DOCS/'dataset_48_nominal_parameter_review_v5.md').write_text('\n'.join(lines)+'\n')
print(f'Wrote v5: {len(objs)} objects; {len(available)} historical candidates; {len(pending)} pending.')
