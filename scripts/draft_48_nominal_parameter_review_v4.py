#!/usr/bin/env python3
"""Generate complete, ranked review lists; never modify runtime configuration."""
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
previous = json.loads((DOCS/'dataset_48_nominal_parameter_review_v3.json').read_text())
out = copy.deepcopy(previous)
out.update(version='nominal_parameter_review_v4',
           baseline='docs/dataset_48_nominal_parameter_review_v3.json',
           status='独立审阅稿：排序和数值仍待用户微调，未启用', enabled=False)
paper_mu = {'paper_cup': .86, 'new_09': .88, 'new_10': .90, 'new_18': .86}
friction_anchors = {
 'glass_cup': ('某硅胶指尖—玻璃瓶约 0.44，静摩擦；非 XHand、非本杯',
               'https://www.sciencedirect.com/science/article/abs/pii/S092188902500315X'),
 'new_02': ('某硅胶垫—苹果静摩擦约 0.8；非 XHand、非本苹果',
            'https://www.mdpi.com/2077-0472/12/11/1802'),
 'new_19': ('某 Ecoflex—木材动摩擦约 0.82；材种及工况不完全匹配',
            'https://link.springer.com/content/pdf/10.1007/s11012-023-01719-5.pdf#page=8'),
}
soft_E_anchors = {
 'new_25': ('指定 PU 海绵压缩模量约 39 kPa，不保证对应本体', 'https://www.mdpi.com/2079-4991/10/12/2365'),
 'new_31': ('两种豆腐换算 E 约 26.5–27.1 kPa，不保证对应本体', 'https://www.nature.com/articles/s41538-024-00330-6'),
}
damage_background = {
 '012_strawberry': ('草莓 15 mm 探头、100 mm/min、7 N 压伤工况；不验证区间端点',
                     'https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf'),
 'new_02': ('带果皮苹果块压缩在约 15.35 N 开始塑性变形；不是整果指腹加载',
            'https://www.mdpi.com/2077-0472/12/11/1802'),
 'goose_egg_lying': ('鹅蛋平板短轴破裂均值约 74 N，长轴约 105 N；不是指腹加载',
                      'https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en'),
}
# This marks confidence in the coarse ordering of whole objects under gentle
# pressure, never confidence in a precise modulus or a failure force.
coarse_soft_order = {'glass_cup','teacup','lightbulb','005_tomato_soup_can',
 'new_17','new_19','new_23','new_25','new_28','new_32'}

for o in out['objects']:
    ident=o['id']; f=o['friction_mu']; s=o['softness']; d=o['damage']
    f['previous_value_v3']=f['value']
    if ident in paper_mu:
        f['value']=paper_mu[ident]
        f['surface_assumption']='干燥纸质外层（假设指腹接触处无光滑覆膜；待核）'
        f['reason']='用户提出的塑料 < 水果 < 纸表面排序下的经验候选；未测量'
        f['evidence_match']='经验排序，非实测'
        f['relatively_supported']=False
    f['outside_v3_range']=not f['prior_range'][0] <= f['value'] <= f['prior_range'][1]
    f['review_confidence']='相对有参照' if ident in friction_anchors else '经验估计'
    f['review_anchor']=None if ident not in friction_anchors else {'description':friction_anchors[ident][0], 'url':friction_anchors[ident][1]}
    # Make the old flag agree with the newly documented field confidence.
    f['relatively_supported']=ident in friction_anchors
    s['coarse_order_review_confidence']='粗分组较有把握' if ident in coarse_soft_order else '用户分组/经验判断，待验证'
    s['fem_E_review_anchor']=None if ident not in soft_E_anchors else {'description':soft_E_anchors[ident][0], 'url':soft_E_anchors[ident][1]}
    d['review_confidence']='低：单指损伤区间未验证'
    d['related_experiment']=None if ident not in damage_background else {'description':damage_background[ident][0], 'url':damage_background[ident][1]}

objs=out['objects']; byid={o['id']:o for o in objs}
assert len(objs)==len(byid)==48 and set(paper_mu)<=set(byid)
assert all(o['softness']['whole_object_subjective_score_1_9'] is not None for o in objs)
assert all(not o['enabled'] and not o['damage']['enabled'] for o in objs)
(DOCS/'dataset_48_nominal_parameter_review_v4.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')

def fmt(x): return f'{x:g}'
def interval(o): return '–'.join(fmt(x) for x in o['damage']['scenario_force_N'])
lines=[
'# 48 个物体：摩擦、软硬、损伤力完整排序 v4', '',
'**仍是供你微调的独立审阅稿，不是最终参数；没有接入仿真、训练或旧模型。**本版只调整四个纸表面的摩擦，尺寸、质量、全部按压分组、FEM 模量和损伤区间均沿用 v3；天然沐浴海绵第 5 组是干态暂定。', '',
'## 把握标记', '',
'- **★ 相对有参照**：某数值有相近物体/材料的实验可参考；不是本物体—XHand 实测。数值及周边顺序仍可调整。',
'- **▲ 粗分组较有把握**：对轻压时整体是否容易明显变形的粗略判断较有把握，**不表示材料 E 或损伤力可靠**。',
'- **△ 有相关实验背景**：存在同类物体或不同加载条件的实验，但不能验证该行损伤区间。',
'- 无标记为经验候选。本表没有任何经过当前 XHand 校准的摩擦、模量或损伤数值。所有损伤区间的端点把握都低，不能诚实地标为高把握。', '',
'## 摩擦：从更容易滑到更不容易滑', '',
'在相同软指腹、干燥接触下，按你的建议整理成 **光滑金属/玻璃 → 塑料 → 水果蔬菜 → 纸** 的候选排序；果冻和豆腐单独假设湿润。水果保持原值，纸杯 0.63→0.86、小食品盒 0.62→0.86、薄纸盒 0.64→0.88、纸筒 0.65→0.90。纸类假设指腹接触面为干燥纸质表层；若覆塑料膜需重排。面包/蛋卷也保留在光滑果蔬之后。', '',
'这只是你我约定的待测关系；粗糙程度不能单独决定摩擦，各种硅胶、载荷和表面处理会改变结果。木块、绒面和海绵不按上面四类硬套。0.01 的差别不表示真实物体已经能如此精确地区分。', '',
'| 顺序 | 物体 | 接触 μ | v3 → v4 | 依据/说明 |',
'|---:|---|---:|---|---|',
]
ordered=sorted(objs,key=lambda o:(o['friction_mu']['value'],o['id']))
for rank,o in enumerate(ordered,1):
    f=o['friction_mu']; ident=o['id']; star=' ★' if ident in friction_anchors else ''
    reason=friction_anchors[ident][0] if ident in friction_anchors else ('纸质表面排序假设' if ident in paper_mu else '经验候选')
    change='—' if f['previous_value_v3']==f['value'] else f"{fmt(f['previous_value_v3'])} → {fmt(f['value'])}"
    lines.append(f"| {rank} | {o['name']} | {fmt(f['value'])}{star} | {change} | {reason} |")
lines.extend(['', '★ 的资料：[玻璃与硅胶指尖](https://www.sciencedirect.com/science/article/abs/pii/S092188902500315X)、[苹果与硅胶垫](https://www.mdpi.com/2077-0472/12/11/1802)、[木材与硅橡胶](https://link.springer.com/content/pdf/10.1007/s11012-023-01719-5.pdf#page=8)。金属 0.42 是按“比玻璃滑一点”调整的候选；钢—硅胶约 0.45 的文献仅是近似背景，不证明当前 0.42。桃子和番茄更高的实验数值及工况差异保留在 [证据表](dataset_48_parameter_candidates_v3.md)。', '',
'## 软硬：按整体轻压时的易变形程度排序', '',
'组号越小越不容易出现明显变形；组内不强行排序。1–8 是**你指定的相对分组标签，不是力—位移或物理单位**；保留未使用的第 7 组。▲ 仅代表粗组相对较有把握。括号中的 E 只给 12 个 FEM 物体，单位 kPa；★ 是 E 的相近材料实验参考，不代表按压顺序已测出。其余刚体没有可用的整体按压物理数值，不能把标签当作模量或仿真参数。', '',
])
groups=defaultdict(list)
for o in objs:groups[o['softness']['whole_object_subjective_score_1_9']].append(o)
for group,rows in sorted(groups.items()):
    names=[]
    for o in rows:
        ident=o['id']; suffix=' ▲' if ident in coarse_soft_order else ''
        if o['group']=='柔软可压缩':
            e=o['softness']['young_modulus_kPa']
            suffix+=f"（E={fmt(e)}"+(' ★' if ident in soft_E_anchors else '')+'）'
        if ident=='new_26':suffix+='（干态暂定）'
        names.append(o['name']+suffix)
    lines.append(f"- **{group} 组**：{'、'.join(names)}。")
lines.extend(['', '四种面包同为 E=100 kPa；果冻 35、豆腐 27 kPa 只是材料初值，不能保证果冻整体一定更硬。当前网球、空瓶、纸杯等是刚体代理，组号不会使它们在当前仿真中变形。海绵与豆腐 E 的参考分别见 [PU 海绵](https://www.mdpi.com/2079-4991/10/12/2365) 和 [豆腐材料](https://www.nature.com/articles/s41538-024-00330-6)。', '',
'## 损伤力：按区间中点从小到大排列', '',
'区间单位 N，指假设的单指单接触区域慢速法向力。排序只为便于审阅：中点只是计算出来的显示顺序，不是实测排序，区间重叠及不同判损类型不能只靠中点比较。**全部数值均是低把握的场景假设**。△ 是相关实验背景，不代表本区间经过验证；† 脆筒 0.5–6 N 是已撤回的历史占位，仅供场景讨论，真实首次裂纹阈值仍未知。', '',
'| 顺序 | 物体 | 候选区间 N | 中点 N（仅排序） | 判损定义 / 依据 |',
'|---:|---|---:|---:|---|',
])
by_damage=sorted(objs,key=lambda o:(sum(o['damage']['scenario_force_N'])/2,o['id']))
for rank,o in enumerate(by_damage,1):
    ident=o['id']; d=o['damage']; mark=(' △' if ident in damage_background else '')+(' †' if ident=='new_15' else '')
    lines.append(f"| {rank} | {o['name']}{mark} | {interval(o)} | {fmt(sum(d['scenario_force_N'])/2)} | {d['criterion']} |")
lines.extend(['', '△ 参考：[草莓压伤工况](https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf)、[苹果块压缩](https://www.mdpi.com/2077-0472/12/11/1802)、[鹅蛋平板破裂](https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en)。薄金属盒、薄玻璃、塑料杯等受壁厚与受力位置影响很大，不能仅凭材质认定损伤力顺序。', '',
'## 参数状态', '',
'果冻质量 68.5 g 仍待核体网格；橡胶鸭的实际 PVC/橡胶材质及中空结构、天然海绵干湿状态待核。现有刚体与 FEM 路径对摩擦的组合规则不同，接入前须把本表的**目标接触对摩擦**转换并验证，见 [接触参数审计](dataset_48_parameter_evidence_v2.md)。[机器可读草案](dataset_48_nominal_parameter_review_v4.json)保留 v3 数值与上述标记，全部条目仍为 disabled。'])
(DOCS/'dataset_48_nominal_parameter_review_v4.md').write_text('\n'.join(lines)+'\n')
print('Wrote v4: 48 friction rows, 48 softness entries, 48 damage rows.')
