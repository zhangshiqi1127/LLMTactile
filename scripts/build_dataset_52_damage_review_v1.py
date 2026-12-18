#!/usr/bin/env python3
"""Independent 52-object candidate update and full, grouped damage review."""
import copy,json
from collections import defaultdict
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'docs';src=json.loads((D/'dataset_55_source_candidates_final_v1.json').read_text());out=copy.deepcopy(src); remove={'new_24':'笔筒','goose_egg_lying':'鹅蛋','new_11':'空薄塑料瓶'}
assert {o['id'] for o in src['objects']}>=set(remove)
out['objects']=[o for o in out['objects'] if o['id'] not in remove];o={x['id']:x for x in out['objects']};out.update(version='dataset_52_damage_review_v1',baseline='docs/dataset_55_source_candidates_final_v1.json',status='52 物体离线候选；用户审阅全部损伤排序，未接入运行',removed_by_user=[{'id':k,'name':v} for k,v in remove.items()]);
o['lightbulb']['mass_g']={'value':21,'kind':'user_specified_nominal_mass','source':'用户指令：灯泡质量先设置为 21 g','note':'用户指定的离线候选质量，非源资产参数，也非实测；保持当前灯泡几何与损伤力不变。'}
for id in ['new_14','new_15']:
 x=o[id];x['reference_contact_friction']={'value':0.87,'kind':'user_reviewed_experience_estimate','source':'docs/dataset_48_nominal_parameter_review_v9.json','note':'沿用用户此前认可的粗糙烘焙外表经验候选；不代表实测或 XHand 配对。参考烘焙食品相似表面，其他研究场景面包假定 0.6，SoftVTBench 点心 PhysX 动摩擦 1.5。不同物体、接触对和引擎不可拼成精确区间；0.87 为经验候选。','contact_surface':'干燥烘焙威化表面 × 近似指腹，未经实测','related_evidence':[{'name':'烘焙食品应用案例','value':0.6,'source':'https://laccei.org/LACCEI2022-BocaRaton/full_papers/FP700.pdf','note':'案例给面包 0.6，接触配对与参数测定方式未明确；不能称为蛋卷/脆筒实测。'},{'name':'SoftVTBench 点心材料动态摩擦','value':1.5,'source':'https://github.com/TuojingAI/SoftVTBench/blob/main/tools/bake_eval_asset_materials.py','note':'PhysX 仿真材料参数；材质、接触对和引擎不同。'}]};x['audit_decision']='保留；摩擦采用用户此前认可的经验候选，待验证';x['v8_recommendation']='保留物体与原外形；采用 0.87 作为未实测接触摩擦初始候选。'
out['rules'].append('用户移除笔筒、鹅蛋、空薄塑料瓶；灯泡质量指定 21 g；粗蛋卷和空脆筒摩擦为先前经用户认可的 0.87 经验候选，未声称实测。')
out['rules'].append('本轮保留所有损伤区间，新增 7 个损伤范围尚待用户审核；中点排序只作审阅。')
assert len(out['objects'])==52 and len(o)==52 and all(not x['enabled'] for x in out['objects'])
for x in out['objects']:
 y=next(z for z in src['objects'] if z['id']==x['id']);assert x['damage_force_N']==y['damage_force_N'] and x['geometry']==y['geometry']
(D/'dataset_52_damage_review_v1.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
groups=defaultdict(list)
for x in out['objects']:
 d=x['damage_force_N'];assert d and len(d['value'])==2;groups[tuple(d['value'])].append(x)
lines=['# 52 个物体的损伤力区间审阅','','现有 55 个独立候选中去掉笔筒、鹅蛋和空薄塑料瓶，剩 52 个；灯泡质量按用户指定设为 21 g。蛋卷与空脆筒的参考摩擦候选均为 0.87，属于此前用户认可的经验点值，并非实测或真实 XHand 接触参数。','', '参考同类烘焙表面：[烘焙场景案例](https://laccei.org/LACCEI2022-BocaRaton/full_papers/FP700.pdf)给面包摩擦 0.6；[SoftVTBench](https://github.com/TuojingAI/SoftVTBench/blob/main/tools/bake_eval_asset_materials.py)点心 PhysX 动摩擦设定为 1.5。接触对、引擎和材料不同，不把两者组成精确物理区间；0.87 保持此前经验取值。','', '以下按**区间中点由小到大**分组，粗体为新增的 7 个。中点只用于排版；区间重叠、损伤定义或受力条件不同，不能据此严格断言前者一定比后者更容易损伤。各值均是虚拟候选；其中蘑菇是其他样本的压伤实验参考，其余新增 6 个是跨物体经验类比，尚待用户确认。','', '| 损伤力区间 N | 物体（粗体是新增物体） |','|---:|---|']
for interval,objs in sorted(groups.items(),key=lambda kv:(sum(kv[0])/2,kv[0][0],kv[0][1])):
 names=['**'+x['name']+'**' if x['id'].startswith('ext_') else x['name'] for x in objs];lines.append(f'| {interval[0]:g}–{interval[1]:g} | '+ '、'.join(names)+' |')
lines += ['', '新增的 7 个依次为：空铝饮料罐、蘑菇、洋蓟、玉米、杨桃、火龙果和胡萝卜。空罐的 1–8 N 借薄塑料杯经验区间；蘑菇 11–13 N 来源于另一样本群的菌盖压伤实验，非 XHand 单指阈值。','', '本轮未修改旧版运行配置、物体几何或其他损伤范围；排序和新增损伤候选均未接入训练。[完整参数 JSON](dataset_52_damage_review_v1.json)；[上一版 55 个候选](dataset_55_source_candidates_final_v1.json)。']
(D/'dataset_52_damage_review_v1.md').write_text('\n'.join(lines)+'\n');print('52 objects; grouped damage intervals',len(groups),'new candidates',sum(x['id'].startswith('ext_') for x in out['objects']))
