#!/usr/bin/env python3
"""Create an offline, source-traceable candidate inventory. No runtime changes."""
import copy, json
from collections import Counter
from pathlib import Path

R=Path(__file__).resolve().parents[1]; D=R/'docs'
v2=json.loads((D/'dataset_48_source_reconstruction_v2.json').read_text())
rep=json.loads((D/'dataset_48_representation.json').read_text())
out=copy.deepcopy(v2); out.update(version='source_reconstruction_v3',baseline='docs/dataset_48_source_reconstruction_v2.json',status='独立来源候选；未接入运行时；跨来源组合不是同一实物实测')
objs={x['id']:x for x in out['objects']}
def ref(value,kind,source,note,**extra): return {'value':value,'kind':kind,'source':source,'note':note,**extra}
dcap='https://arxiv.org/html/2611.08005#S3'
materials={'paper':(700,400000,.30,.55,.42),'glass':(2500,70000000,.23,.35,.25),'plastic':(950,1500000,.35,.45,.32),'soft_foam':(35,80,.30,.70,.55),'plush_fill':(45,30,.35,.75,.60)}
def friction(mat):
 rho,E,nu,stat,dyn=materials[mat]
 return ref(dyn,'external_category_simulation_preset',dcap,'DCAP 类别级模拟材料表；动态/静态摩擦的接触配对、引擎和 XHand 不同，不可视为实测 XHand 摩擦。',static=stat,material=mat)
def mass(oid,rho,src=dcap):
 shape=rep[oid]; assert shape['closed'] and shape['solid_orientation']
 return ref(round(shape['volume_cm3']*rho/1000,3),'derived_external_preset_density',src,'闭合表面体积 × 借用密度；依赖网格为均质实心物体的假设，非同一物体测量。',volume_cm3=shape['volume_cm3'],density_kg_m3=rho)
def setrigid(oid,mat,massref,reason):
 o=objs[oid];o['mass_g']=massref;o['reference_contact_friction']=friction(mat);o['audit_decision']='跨来源候选';o['audit_reason']=reason;o['notes'].append('外形、质量和摩擦可能来自不同对象或材料预设；仅供仿真验证，不代表一体化实测。')
def setsoft(oid,mat,reason):
 o=objs[oid];rho,E,nu,_,_=materials[mat];o['mass_g']=mass(oid,rho);o['young_modulus_kPa']=ref(E,'external_category_simulation_preset',dcap,'通用类别参数；不是该物体材料辨识。');o['poisson_ratio']=ref(nu,'external_category_simulation_preset',dcap,'通用类别参数；不是该物体材料辨识。');o['density_kg_m3']=ref(rho,'external_category_simulation_preset',dcap,'通用类别参数；不是该物体材料辨识。');o['source_simulation_material_friction']=friction(mat); t=f'risk_mvp/assets/expansion_48/preflight_v1/meshes/{oid}/fem_candidate_tets.npz';assert (R/t).is_file();o['geometry']['tetrahedra_npz']=t;o['geometry']['status']='existing_tets_dynamic_unvalidated';o['audit_decision']='跨来源候选';o['audit_reason']=reason

wood=json.loads((R/'risk_mvp/assets/expansion_48/prl_wood_scaled_v3/provenance.json').read_text());o=objs['new_19'];s=wood['source'];o['geometry']={'path':wood['xml'],'bbox_mm':wood['bbox_mm'],'format':'MuJoCo MJCF','status':'scaled_mujoco_compiled_genesis_unvalidated','source':s,'scale':wood['uniform_scale']};o['mass_g']=ref(round(wood['mass_kg']*1000,4),'scaled_source_mass',s,'源模型 729 g；几何等比缩小，按质量 ∝ 缩放比例³，假设密度不变。');o['reference_contact_friction']=ref(wood['mujoco_sliding_friction'],'source_mujoco_geom_parameter',s,'原模型滑动摩擦，源模型设定值，不等于 XHand 实测。');o['audit_decision']='补齐（同源缩放）';o['audit_reason']='PRL/YCB 木块 MJCF 缩放，几何、质量及摩擦一致派生；MuJoCo 编译通过，Genesis 未验证。'
setrigid('paper_cup','paper',ref(3.6,'similar_object_measured','https://deligrasp.github.io/assets/dg.pdf#page=3','DeliGrasp 75 mm 空纸杯的质量；不同纸杯，当前网格约 68.5 mm。'),'相似纸杯实测质量 + DCAP 纸材模拟摩擦；刚体模型不模拟杯壁屈曲。')
setrigid('glass_cup','glass',ref(164,'similar_product','https://www.okcandle.com/products/tempered-water-glass-glass-tumbler.html','相似玻璃杯 60×103 mm、164 g；非同一模型。'),'相似产品质量 + DCAP 玻璃摩擦；参考值非与 XHand 匹配的接触值。')
setrigid('new_10','paper',mass('new_10',700),'纸筒网格体积×纸板密度，借用纸板摩擦；纸壁几何厚度与材料近似会影响质量，刚体不模拟屈曲。')
setrigid('new_13','plastic',mass('new_13',950),'薄塑料杯网格体积×通用塑料密度；应复查壁厚和模型体积，刚体不模拟杯壁形变。')
setrigid('new_16','plastic',mass('new_16',950),'现有花盆按通用塑料近似，不证明原始花盆材质；几何体积和壁厚需复核。')
setrigid('new_20','plastic',mass('new_20',950),'按均质实心塑料玩具近似；实际玩具常为空心，模型体积和质量可能偏差较大。')
setsoft('new_26','soft_foam','借用软泡沫通用参数近似天然沐浴海绵；不是天然海绵材料实测，质量基于现有体积。')
setsoft('new_28','plush_fill','毛绒填充预设均质近似整个玩具，包含表皮摩擦的近似；质量约 9 g，表皮、填充和动态稳定性未验证。')
# Tofu: transfer an independent gel preset, not a measured tofu parameter set.
o=objs['new_31'];p=json.loads((R/'risk_mvp/assets/expansion_48/nedo_presets_v1/presets.json').read_text());m=p['presets']['jelly'];src=p['source'];o['mass_g']=mass('new_31',m['density'],src)
for k,val in [('young_modulus_kPa',m['youngModulus']/1000),('poisson_ratio',m['poissonRatio']),('density_kg_m3',m['density'])]:o[k]=ref(val,'borrowed_gel_simulation_preset',src,'用凝胶预设近似豆腐；非豆腐材料辨识。')
o['source_simulation_material_friction']=ref(m['friction'],'borrowed_gel_simulation_preset',src,'凝胶预设摩擦，不是豆腐—XHand 实测。');o['source_simulation_damping_rate_s-1']=m['dampingRate'];t='risk_mvp/assets/expansion_48/preflight_v1/meshes/new_31/fem_candidate_tets.npz';assert (R/t).exists();o['geometry']['tetrahedra_npz']=t;o['geometry']['status']='existing_tets_dynamic_unvalidated';o['audit_decision']='跨来源候选';o['audit_reason']='豆腐外形借用 NeDO 果冻预设；该 E 量级与部分文献豆腐样本接近，但不是同一材料，摩擦与泊松比也未单独测量。';o['additional_reference']='https://www.nature.com/articles/s41538-024-00330-6.pdf'
# Jelly: keep source preset, replace shell by a closed volumetric candidate, retain dynamic warning.
o=objs['new_30'];j=json.loads((R/'risk_mvp/assets/expansion_48/jelly_solid_v3/audit.json').read_text());o['geometry'].update(path=j['surface'],tetrahedra_npz=j['tetrahedra'],bbox_mm=j['bbox_mm'],status='solid_tet_static_checks_passed_grasp_dynamics_unvalidated');o['mass_g']=ref(round(j['volume_cm3'],3),'derived_from_borrowed_preset',src,'实心表面体积×NeDO 果冻密度；现有网格动态稳定性未验证。',volume_cm3=j['volume_cm3']);o['notes']=[n for n in o['notes'] if '66.17 cm³' not in n];o['notes'].append('旧 66.17 cm³ 壳状候选已在本清单替换为实心表面；旧文件未改。');o['audit_decision']='参数候选（动态风险）';o['audit_reason']='预设参数齐全，实心网格静态体积和四面体方向检查通过；旧抓取中同形状曾接近塌缩，新预设尚未验证。'
# Keep existing two source candidates as-is, while saving superior alternatives for review.
o=objs['new_09'];source='https://huggingface.co/datasets/projectsim/simready-assets/tree/eb84f166d4946dd875f78736f56cffb7770138f1/pasta_box';o['alternatives']=[{'name':'ProjectSim 意面纸盒','geometry':'risk_mvp/assets/expansion_48/projectsim_pasta_v3/pasta_box/simready_usd/pasta_box.usd','bbox_mm':[160,65,270.12],'mass_g':34.5,'mass_basis':'VLM 分件估计','material':'cardboard','static_friction':0.45,'dynamic_friction':0.35,'friction_pair':'dry steel','source':source,'limitations':'源模型为带盖铰接刚体，未说明为空盒；很高，Genesis 未验证，不能模拟纸壁压皱。'}];o['audit_reason']+=' 新增 34.5 g ProjectSim 意面纸盒备选，其尺寸和动力学需复核。'
o=objs['teacup'];o['audit_reason']+=' 保留此同源替换，避免未经充分根据把它降级为跨来源拼接。'
# Bottle demo: a matching dataset asset/config, but no evidence of an empty thin-walled bottle or license.
g=json.loads((R/'risk_mvp/assets/expansion_48/grip_demo_v3/audit.json').read_text());o=objs['new_11'];o['alternatives']=[{'name':'GRIP 刚体小瓶','geometry':g['files'][0]['path'],'record':g['files'][1]['path'],'bbox_mm':g['mesh_audit']['bbox_mm'],'density_kg_m3':1000,'derived_mass_g':round(g['mesh_audit']['derived_mass_g'],4),'object_friction':g['object_config']['object_fric'],'source':g['source'],'limitations':'记录对象为刚体；空瓶/薄壁属性、材质、许可未确认；无纹理，尺寸小；摩擦不是 XHand 配对。'}];o['audit_decision']='替换备选（条件未明）';o['audit_reason']='GRIP 同源网格与物理记录逐顶点对应，来源为作者示例；但空薄瓶结构和数据许可未核实，不能直接算完成。'
# Keep research leads, not invented full parameters.
objs['goose_egg_lying']['audit_reason']+=' 鹅蛋平均质量 163.69 g 可查，但未找到蛋壳匹配摩擦；纸板摩擦不可替代。'
objs['lightbulb']['audit_reason']+=' 可查 A60 LED 灯泡约 40 g，但具体灯罩可能为塑料，不能直接套玻璃摩擦。'
objs['new_14']['audit_reason']+=' 外形可用已有威化卷，但没有同类外观、质量和接触摩擦齐全的参数集。'
objs['new_15']['audit_reason']+=' 有脆筒压缩文献但不是摩擦或相同模型的完整参数集；暂保留。'
objs['new_24']['audit_reason']+=' 材质未知，不能把外观直接认定为塑料或木头。'
objs['new_29']['audit_reason']+=' 空心鸭不能使用均质实心体积×橡胶密度来代表真实质量；仍需壳体模型和匹配材料。'
out['rules'] += ['v3 材料表是其他研究的类别级模拟设定，不等于同源、同实物的配套测量；跨来源结果单列。','刚体默认不呈现薄壁屈曲、脆裂；旧损伤区间为独立的虚拟判据，几何替换后需重新确认。','软体弹性参数之外仍需关注网格、模型、阻尼、接触与数值求解设置。']
assert len(out['objects'])==48 and len(objs)==48 and all(not x['enabled'] for x in out['objects'])
assert all(x['damage_force_N']==old['damage_force_N'] for x,old in zip(out['objects'],v2['objects']))
(D/'dataset_48_source_reconstruction_v3.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(Counter(x['audit_decision'] for x in out['objects']))
