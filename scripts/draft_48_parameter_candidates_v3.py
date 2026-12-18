"""Create review-only v3 parameter evidence audit, independent of simulator code."""
from __future__ import annotations
import copy, json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs'
v2=json.loads((DOC/'dataset_48_parameter_candidates_v2.json').read_text())
sources=copy.deepcopy(v2['new_sources'])
sources.update({
 'paper_deli':{'description':'DeliGrasp 空纸杯样本宽约 75 mm，质量 3.6 g；Fmin 是抓稳估算，不是损伤力。','url':'https://deligrasp.github.io/assets/dg.pdf#page=3'},
 'container_case':{'description':'6 英寸 PP 盒每箱 171 个，整箱重 10.59 磅；平均每盒含箱均摊约 28.1 g，无法确知单盒净重及与模型的一致性。','url':'https://www.innopak.com/wp-content/uploads/2020/09/Rigid_Microwavable_Carry_Out_Containers_4.1_IPSS.pdf'},
 'pokeflex':{'description':'PokeFlex 海绵 220×120×61 mm、28 g、拟合力位移刚度 1045 N/m；不同于杨氏模量，不是本模型数值。','url':'https://pokeflex-dataset.github.io/'},
 'fruit_individual':{'description':'同一研究 n=10：桃 136.57±8.40 g、苹果 160.70±14.34 g、猕猴桃 80.51±3.78 g、梨 173.30±12.22 g。尺寸及品种见原文；均值±标准差不是整体实物范围。','url':'https://www.mdpi.com/2304-8158/14/14/2521'},
 'peach_mass':{'description':'水蜜桃样本重力 1.20–2.27 N（约 122–231 g），三轴尺寸随样本变化；并非相同 62 mm 桃子的重量分布。','url':'https://ijabe.org/index.php/ijabe/article/download/7901/pdf/30480#page=6'},
 'kiwi_size':{'description':'490 个猕猴桃的质量均值 97.9 g、长度 65.9 mm。不是现有模型实测。','url':'https://www.mdpi.com/1424-8220/16/7/1012'},
 'bread_crumb':{'description':'文献总结：50 mm 面包块压缩模量 8–18 kPa；与不同面包、面包皮及整只模型不能直接等同。','url':'https://ifst.onlinelibrary.wiley.com/doi/10.1111/ijfs.13671'},
})
fruit_ids={'015_peach','new_02','new_04','new_05'}
source_compat={
 # Descriptions state what the source actually compares, never imply exact XHand.
 'same_kind_friction':{'015_peach','new_02','new_06','glass_cup'},
 'silicone_surface':{'new_09','new_10','new_19','005_tomato_soup_can','new_17','new_22','new_23','paper_cup'},
 'soft_specific':{'012_strawberry','015_peach','new_02','new_04','new_05','new_06','new_08','new_25','new_31'},
 'damage_related':{'012_strawberry','goose_egg_lying'},
 # The first two are standard/matching benchmark target, still no exact physical specimen measured.
 'matched_product':{'056_tennis_ball','005_tomato_soup_can','new_17','new_18','new_23'},
}
change_log=[]
out=[]
for before in v2['objects']:
 o=copy.deepcopy(before); i=o['id']
 # All input material is documentary only; label status for every parameter separately.
 if i in fruit_ids:
  refs=o['mass_g']['field_evidence_ids']
  if 'fruit_individual' not in refs:refs.append('fruit_individual')
 if i=='015_peach':
  o['mass_g']['field_evidence_ids'].append('peach_mass')
  # A baseline near the matched 62 mm fruit, not a population distribution or a scale range.
  o['mass_g']['range']=[105,165]
  o['mass_g']['v3_basis']='当前模型约 62 mm；同类样本约 63–65 mm、136.57±8.40 g。105–165 g 是针对当前尺寸的人工宽范围，未对模型实例测量。122–231 g 的另一组跨尺寸样本单列，不直接给固定模型。'
  change_log.append('桃子质量 80–230 → 105–165 g（当前约 62 mm 模型的暂定范围；跨尺寸样本另记）')
 if i=='new_04':o['mass_g']['field_evidence_ids'].append('kiwi_size')
 if i=='paper_cup':
  o['mass_g']['field_evidence_ids'].append('paper_deli')
  o['mass_g']['range']=[3,15]
  o['mass_g']['v3_basis']='参考 75 mm 空纸杯 3.6 g 及其他规格，3–15 g 是扩充后的同类候选，非当前模型实测。'
  change_log.append('纸杯质量 5–15 → 3–15 g；补上 DeliGrasp 宽 75 mm、3.6 g 的同类样本')
 if i=='new_12':o['mass_g']['field_evidence_ids'].append('container_case')
 if i=='new_25':
  o['stiffness']['whole_object_stiffness_reference']={'estimated_N_per_m':1045,'source_id':'pokeflex','status':'different larger specimen and loading; not a FEM Young modulus'}
 if i=='new_30':
  o['mass_g']['v3_needs_geometry_review']=True
  o['mass_g']['v3_geometry_note']='FEM 候选体积 66.17 cm³，仅为视觉轴对齐包围盒体积约 381.8 cm³ 的 17.3%；需检查内部几何，不以此证明资产为完整果冻。65–72 g 仅在当前候选体积确实代表实体时成立。'
 if i.startswith('bread_'):
  o['stiffness']['field_evidence_ids'].append('bread_crumb')
  o['stiffness']['alternative_crumb_measurement_kPa']=[8,18]
  o['stiffness']['alternatives_note']='8–18 kPa 为面包块实验参考，不可直接取代整只模型值；旧 SoftVTBench 模拟设定与之分开。'
 if i=='new_15':
  d=o['damage_force_N']
  d['legacy_v2_exploratory_range_N']=d['range']
  d['range']=None
  d['v3_reason']='撤回无直接依据的 0.5–6 N 作为建议阈值；相关论文 8.28–21.66 N 是 50 mm 压头的压缩峰值，不是首次裂纹的 XHand 阈值。两者均单列，等待定义和验证。'
  d['alternative_reported_peak_N']=[8.28,21.66]
  change_log.append('冰淇淋脆筒损伤阈值暂不定；保留 v2 的 0.5–6 N 为历史合成情景，8.28–21.66 N 为另一工况峰值')
 fields=['mass_g','friction_mu','stiffness','damage_force_N']
 # Category is degree of evidence match to target setup, not numerical accuracy.
 for field in fields:
  v=o[field]; ids=v['field_evidence_ids']
  if field=='mass_g':
   cat=('A' if i in source_compat['matched_product'] else 'B' if ids and i not in {'new_07','new_12','new_21','new_27'} and not set(ids)<={'fruit_bg','veg_bg'} else 'C')
   kind=('标准/标称同款，仍需确认缩放和实物状态' if cat=='A' else '同类样品或密度推算' if cat=='B' else '背景或估计；未匹配当前尺寸与内容')
  elif field=='friction_mu':
   cat='B' if i in source_compat['same_kind_friction'] | source_compat['silicone_surface'] else 'C'
   kind=('同类表面—硅胶替代接触，非 XHand 实测；静动摩擦可能不同' if cat=='B' else '经验范围；引用如有也是弱类比，不能反推 XHand 摩擦')
  elif field=='stiffness':
   if v['young_modulus_kPa_range'] is None:cat='NA';kind='未设置或不适用该整体 E；薄壳刚度受结构影响'
   elif i in source_compat['soft_specific']:cat='B';kind='同类实物材料或整果测试；不等于本资产、局部接触或 FEM 的 E'
   elif i.startswith('bread_'):cat='B';kind='旧仿真材料设置＋面包块实验；不等于同一物体的实测 E'
   else:cat='C';kind='假设或弱类比；不是已证实材料模量'
  else:
   cat='B' if i in source_compat['damage_related'] else 'C'
   kind=('同类物体加载或压伤工况，可供讨论；不同于当前指腹阈值' if cat=='B' else '人工情景；来源若有仅作不同判据或加载条件的背景')
   if i=='new_15':cat='C';kind='当前未定；已有压缩峰值非首次裂纹阈值'
  v['v3_evidence_match']=cat;v['v3_evidence_explanation']=kind
  v['v3_endpoints_verified']=False
  v['v3_notes']='不等于相同条件下的实测分布；须后续验证。'
 o['enabled']=False;o['damage_force_N']['enabled']=False
 out.append(o)
assert len(out)==48 and len({o['id'] for o in out})==48
assert {o['id'] for o in out}=={o['id'] for o in v2['objects']}
for o in out:
 for field in ('mass_g','friction_mu','stiffness','damage_force_N'):
  assert all(k in sources for k in o[field]['field_evidence_ids'])
  if field in ('mass_g','friction_mu','damage_force_N'):
   x=o[field]['range'];assert x is None or 0 <= x[0] <= x[1]
 assert not o['enabled'] and not o['damage_force_N']['enabled']
output={'version':'review-v3','based_on':'docs/dataset_48_parameter_candidates_v2.json',
 'warning':'Documentation only; all values provisional, no measured XHand pair friction or verified physical damage distribution; not a loader configuration.',
 'evidence_levels':{'A':'标准／同款资产的匹配背景，仍非当前样本实测','B':'同类样品或近似材料／加载，不能证明范围端点','C':'估计、弱类比或不同判据，暂不构成数值验证','NA':'该建模方式下未设或不适用整体杨氏模量'},
 'changes':change_log,'sources':sources,
 'qualitative_user_judgments':{
   'status':'review_only_not_applied_to_sampling_or_parameters',
   'interpretation':'pairwise subjective judgment under ordinary dry clean conditions; not measured coefficients or material moduli',
   'friction_easier_to_slip':[
      {'more_slippery':'new_02','less_slippery':'new_01','condition':'apple skin vs banana peel'},
      {'more_slippery':'glass_cup','less_slippery':'new_11','condition':'outer surface glass cup vs empty plastic bottle'},
      {'more_slippery':'005_tomato_soup_can','less_slippery':'new_09','condition':'metal can vs paper box outer surface'}],
   'whole_object_light_press_deformation':[
      {'more_deformable':'new_25','less_deformable':'new_31','condition':'assumed dry kitchen sponge vs medium tofu'},
      {'approximately_equal':['new_30','new_31'],'condition':'ordinary jelly and medium tofu; uncertainty, not identical modulus'},
      {'more_deformable':'bread_kaiser','less_deformable':'015_peach','condition':'small bread roll vs ripe peach; representative bread subtype assumed'}]},
 'objects':out}
(DOC/'dataset_48_parameter_candidates_v3.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
def rng(x):return '待定' if x is None else '–'.join(str(y) for y in x)
def cell(f, field):
 x=f[field];v=x['young_modulus_kPa_range'] if field=='stiffness' else x['range']
 links='、'.join('['+k+'](#'+k+')' for k in x['field_evidence_ids']) or '无匹配链接'
 return rng(v)+' '+x['v3_evidence_match']+'（'+links+'）'
lines=['# 48 个物体：独立参数候选 v3（待审阅）','',
'本表针对 [v2 草案](dataset_48_parameter_candidates_v2.md) 补漏并逐项标明证据匹配度。它是**静态审阅材料，不是可执行仿真配置**；没有改旧 16 个物体、已训练模型及现有测试，也没有跑抓取实验。所有范围端点都不是该实例的实测统计区间。', '',
'等级含义（针对资料与当前对象／场景的接近程度，不代表端点准确率）：**A** 同款标称或相应标准；**B** 同类样本或材料、接触条件近似；**C** 经验估计、弱类比或实验判据不同；**NA** 当前模型没有设置或不适用整体 E。即便是 A、B 也必须核对尺寸、样品、表面、求解器，不能称为实测 XHand 值。', '',
'**核对结果**：桃子质量补上遗漏来源，当前约 62 mm 模型单列 105–165 g 的初步假设；122–231 g 的资料包含多种尺寸，不能直接作为固定模型质量。苹果、猕猴桃、梨补上整果质量参考。纸杯质量补入宽 75 mm、重 3.6 g 的 DeliGrasp 样本，候选改为 3–15 g。脆筒首次开裂阈值改为待定，旧 0.5–6 N 保留为历史假设；文献 8.28–21.66 N 是另一工况的压缩峰值，并未证明首次破裂阈值。', '',
'面包另列面包块 E=8–18 kPa 的文献参考，v2 旧仿真设定暂保留在表内：二者加载几何、表皮和材料均可能不同，**不应当将其中一组直接当作另一组的标定结果**。鹅蛋的平板短轴／长轴破裂平均力约 74／105 N，仅能作为不同接触条件下的背景。', '',
'摩擦是一项指腹—物体接触对的有效系数草案；真实硅胶实验、静摩擦和动摩擦均不是 XHand 实测。F 是单接触区域法向力的合成判据，旧面包使用拇指力的实现不相同；除脆筒外 F 暂保留 v2 探索范围，所有范围都未经验证。别把坚固物体的假设阈值误当作实际破坏力或强制造损坏。', '',
'尺寸是模型轴对齐包围盒，当前基准尺度 1.0；质量与体积、材质、空满状态应联合设定。果冻与豆腐依赖当前 FEM 体网格体积。果冻体网格体积约 66.17 cm³，仅为视觉包围盒体积约 381.8 cm³ 的 17.3%；是否完整代表果冻内部尚未确认，因此质量候选暂缓使用。','',
'| 物体 | 模型尺寸 mm | 质量 g | 接触摩擦 μ | 杨氏模量 E kPa | 损伤力 F N |', '|---|---|---|---|---|---|']
for o in out:lines.append('| '+' | '.join([o['name'],'×'.join(str(x) for x in o['size_xyz_mm']),*[cell(o,f) for f in ('mass_g','friction_mu','stiffness','damage_force_N')]])+' |')
lines+=['','## 证据与待核查问题','',
'- 大多数摩擦只属于 C：没有对应 XHand 指腹的实测，排序清单只用于收集相对判断。[相对排序审阅单](dataset_48_parameter_ranking_review.md)。',
'- 水果、面包的相对硬度受到成熟度、接触面积及结构影响；材料 E、整物体在手指下的力—位移、损伤力是三个不同量。',
'- 纸、空心橡胶鸭、海绵和毛绒的结构不应只用均匀实体 E 判断；标出与手接触的面以及加载位置。PokeFlex 大海绵报告 1045 N/m，是整物体拟合刚度，不能直接当作杨氏模量。[来源](https://pokeflex-dataset.github.io/)',
'- 数值的可用性还依赖仿真中的刚体与 FEM 摩擦组合方式、单位、密度和接触力定义；此处未进行任何仿真标定。',
'- 对 v2 的遗漏、冲突和未决项的逐项记录见 [核对记录](dataset_48_parameter_audit_v3.md)。','', '## 样本与参考链接','']
used=set(k for o in out for f in ('mass_g','friction_mu','stiffness','damage_force_N') for k in o[f]['field_evidence_ids'])
for k in sorted(used):lines.append(f'- <a id="{k}"></a> **{k}**：{sources[k]["description"]} [来源]({sources[k]["url"]})')
lines.append('')
(DOC/'dataset_48_parameter_candidates_v3.md').write_text('\n'.join(lines))
print('rows:',len(out),'match counts:',{f:dict(Counter(x[f]['v3_evidence_match'] for x in out)) for f in ('mass_g','friction_mu','stiffness','damage_force_N')})
