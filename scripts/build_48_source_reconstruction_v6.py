#!/usr/bin/env python3
"""Keep user-rejected objects and track sourced friction; never alter runtime."""
import copy,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'docs';old=json.loads((D/'dataset_48_source_reconstruction_v5.json').read_text());p=copy.deepcopy(old);p.update(version='source_reconstruction_v6',baseline='docs/dataset_48_source_reconstruction_v5.json',status='研究候选；保留用户拒绝替换的三类；不接入运行时')
o={x['id']:x for x in p['objects']}
for id,rejected in [('new_14','马卡龙、夹心饼干'),('new_15','带冰淇淋脆筒'),('new_24','手摇笔刨')]:
 x=o[id];x['v6_recommendation']='保留原物体；继续寻找配套质量与接触摩擦。用户已拒绝本次替换建议。';x['audit_decision']='用户要求保留；关键参数待补';x['audit_reason']='用户明确拒绝以'+rejected+'替换；现有外形保留，参数继续补查。';x['user_rejected_replacements']=rejected
 for a in x.get('alternatives',[]):a['user_rejected_as_replacement']=True
x=o['lightbulb'];src='https://www.sciencedirect.com/science/article/pii/S092188902500315X';x['reference_contact_friction']={'value':.44,'kind':'similar_pair_measured_static_friction','source':src,'note':'Shore 30 硅胶指腹—玻璃瓶滑落测试推算；不是灯泡、XHand、动摩擦的直接测量。仅当选用玻璃灯罩接触近似时参考；XDen 灯罩材质仍待确认。','contact_surface':'玻璃瓶 × Shore 30 硅胶','friction_regime':'static','number_of_weight_conditions':3};x['v6_recommendation']='保留灯泡；候选静摩擦参考 0.44 来自硅胶—玻璃瓶，灯泡材质和许可待核。';x['audit_decision']='跨来源参考（灯罩材质待核）';x['audit_reason']='玻璃—硅胶指腹实测 0.44 作为玻璃灯罩近似；XDen 资产质量可作为另一候选但不能与旧外形无条件混用。'
x=o['goose_egg_lying'];x['friction_evidence_v6']=[{'value':0.47,'type':'不同蛋类静摩擦平均','species':'鹌鹑蛋','counterpart':'橡胶板','source':'https://jssae.journals.ekb.eg/article_226623_3fda57b9f4ab2348c801ba5d20f73c80.pdf','notes':'五枚鹌鹑蛋固定后倾斜测量；不等于鹅蛋或 XHand。'}, {'value_range':[.079,.11],'type':'不同蛋类静摩擦组均值范围','species':'鸡蛋','counterpart':'橡胶板','source':'https://www.academia.edu/77894304/Mechanical_Behavior_and_Physical_Properties_of_Chicken_Egg_as_Affected_by_Different_Egg_Weights','notes':'不同重量组均值，非鹅蛋，与鹌鹑蛋结果有显著差异；不可拼成置信区间。'}];x['v6_recommendation']='保留鹅蛋；相关实验结果差别大，不给伪精确的鹅蛋摩擦单值。';x['audit_reason']='未找到可核实的鹅蛋—XHand 接触实验；相关鸡蛋/鹌鹑蛋数据留作分开的参照，不自动取均值。'
for x in p['objects']:
 if 'v6_recommendation' not in x:x['v6_recommendation']=x['v5_recommendation']
p['rules'].append('用户明确拒绝三项替换：粗蛋卷、空脆筒、笔筒均保留；历史选项仅为记录，不能默认采纳。')
assert len(p['objects'])==48 and all(not x['enabled'] for x in p['objects']);assert all(a['id']==b['id'] and a['damage_force_N']==b['damage_force_N'] for a,b in zip(old['objects'],p['objects']))
(D/'dataset_48_source_reconstruction_v6.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n');print('wrote baseline v6, 48 objects, legacy damage unchanged')
