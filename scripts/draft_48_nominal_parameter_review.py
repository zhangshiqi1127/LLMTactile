"""Standalone nominal values and review rankings; not a simulator configuration."""
import json
from decimal import Decimal, ROUND_HALF_UP
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs'
src=json.loads((DOC/'dataset_48_parameter_candidates_v3.json').read_text())

def q(x):return float(Decimal(str(x)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))
def mid(pair):return q((pair[0]+pair[1])/2)
def fmt(x):return str(int(x)) if float(x).is_integer() else str(x)
# Explicitly chosen points close to comparative evidence; these remain uncertain proxies.
MU_OVERRIDE={'new_02':.8,'new_01':.85,'015_peach':1.15,'new_06':1.2,
             'glass_cup':.44,'005_tomato_soup_can':.45,'new_17':.45,'new_19':.8}
MU_REASON={
 'new_02':'同类苹果—硅胶静摩擦约 0.8；非 XHand 实测',
 'new_01':'在 v3 范围内按用户判断设高于苹果，非实测；已到候选上端',
 '015_peach':'参考同类桃—硅胶约 1.044–1.328，1.15 为待验证代理',
 'new_06':'同类番茄—硅胶实验约 1.41；1.20 是待验证代理',
 'glass_cup':'同类玻璃瓶—硅胶指尖静摩擦实验约 0.44；非 XHand 或同一杯',
 '005_tomato_soup_can':'Dragon Skin 30—钢动摩擦实验在某压力下约 0.45，涂层与静摩擦待核',
 'new_17':'同钢表面近似；罐表面涂层可能不同',
 'new_19':'Ecoflex—木材动摩擦样本约 0.82，0.80 为待验证近似',
}
# Independent ordinal scores for perceived whole-object deformation, NOT Young's modulus.
SOFT={
'012_strawberry':7,'015_peach':4,'014_lemon':2,'018_plum':5,
'paper_cup':4,'glass_cup':1,'teacup':1,'lightbulb':1,
'056_tennis_ball':4,'061_foam_brick':7,'005_tomato_soup_can':1,'goose_egg_lying':1,
'bread_cinnamon_roll':7,'bread_braid':7,'bread_kaiser':6,'bread_sesame_ring':6,
'new_01':4,'new_02':2,'new_03':2,'new_04':3,'new_05':2,'new_06':5,'new_07':3,'new_08':3,
'new_09':4,'new_10':3,'new_11':6,'new_12':5,'new_13':5,'new_14':1,'new_15':1,'new_16':4,
'new_17':1,'new_18':3,'new_19':1,'new_20':2,'new_21':3,'new_22':2,'new_23':1,'new_24':2,
'new_25':9,'new_26':8,'new_27':7,'new_28':9,'new_29':7,'new_30':8,'new_31':8,'new_32':8}
# FEM solid materials: experimental comparable samples 27 kPa tofu, 39 kPa PU sponge.
E_OVERRIDE={'new_31':27,'new_25':39,'015_peach':290,'new_02':360,'new_04':720,'new_05':360,
            '012_strawberry':29.55,'new_06':410.3,'new_08':166}
E_REASON={'new_31':'同类豆腐样本 E≈26.5–27.1 kPa；几何和配方不同',
          'new_25':'指定 PU 海绵样本 E≈39 kPa；当前海绵表层与配方未确认',
          '015_peach':'整果平板测试样本约 290 kPa；当前刚体代理不使用',
          'new_02':'整果平板测试样本约 360 kPa；当前刚体代理不使用',
          'new_04':'整果平板测试样本约 720 kPa；成熟度影响大、刚体代理不使用',
          'new_05':'整果平板测试样本约 360 kPa；当前刚体代理不使用',
          '012_strawberry':'一次草莓样本约 29.55 kPa；当前刚体代理不使用',
          'new_06':'一次小番茄样本约 410.3 kPa；不是当前番茄实测',
          'new_08':'一次青椒样本约 166 kPa；不一定匹配当前彩椒'}
# The object and the user's intended physical damage definition differ; ranks are hypotheses.
rows=[]
for x in src['objects']:
 i=x['id']; mass=x['mass_g']['range']; fr=x['friction_mu']['range']; elastic=x['stiffness']['young_modulus_kPa_range']; damage=x['damage_force_N']['range']
 mu=MU_OVERRIDE.get(i,mid(fr)); e=E_OVERRIDE.get(i,mid(elastic) if elastic is not None else None)
 is_soft=x['group']=='柔软可压缩'
 # Cone's historic 0.5–6 N is never reinstated as a supported physical interval.
 scenario=damage if damage is not None else x['damage_force_N'].get('legacy_v2_exploratory_range_N')
 assert scenario and fr[0] <= mu <= fr[1] and (elastic is None or elastic[0] <= e <= elastic[1])
 rows.append({'id':i,'name':x['name'],'group':x['group'],'bbox_mm':x['size_xyz_mm'],
  'size_choice':'existing model bbox at scale 1.0; not midpoint of an empirical size interval',
  'mass_g':{'value':mid(mass),'prior_range':mass,'choice':'midpoint','evidence_match':x['mass_g']['v3_evidence_match'],
            'needs_geometry_review':bool(x['mass_g'].get('v3_needs_geometry_review'))},
  'friction_mu':{'value':mu,'prior_range':fr,'evidence_match':x['friction_mu']['v3_evidence_match'],
                 'reason':MU_REASON.get(i,'v3 候选范围的中点；非实测；仍需用户审阅和仿真验证'),
                 'relatively_supported':i in {'new_02','015_peach','new_06','glass_cup','005_tomato_soup_can','new_17','new_19'}},
  'softness':{'whole_object_subjective_score_1_9':SOFT[i],
              'status':'ordinal review index under gentle pressing, not stiffness or calibrated material parameter',
              'includes_user_pairwise_judgment':i in {'new_25','new_31','new_30','bread_kaiser','015_peach'},
              'young_modulus_kPa':e,'young_modulus_role':'FEM 候选' if is_soft else ('仅描述性背景；当前刚体不生效' if e is not None else '未设；整体刚度取决于结构'),
              'young_modulus_evidence_match':x['stiffness']['v3_evidence_match'],
              'young_modulus_reason':E_REASON.get(i,'v3 杨氏模量范围中点；非该物体实测' if e is not None else '没有可比较的整体 E'),
              'relatively_supported_E':i in E_OVERRIDE},
  'damage':{'scenario_force_N':scenario,'interval_midpoint_N_for_review':mid(scenario),
            'criterion':x['damage_force_N']['criterion'],
            'evidence_match':x['damage_force_N']['v3_evidence_match'],
            'is_previously_retracted_cone_placeholder':i=='new_15',
            'physical_threshold_range':None,
            'source_keys':x['damage_force_N']['field_evidence_ids'],
            'reason':'用户讨论用的历史合成区间；不是实测或校准的物理阈值；不同损坏定义的范围不能严格跨物体比较'},
  'enabled':False})
assert len(rows)==48 and len(set(r['id'] for r in rows))==48 and set(SOFT)=={r['id'] for r in rows}
b={r['id']:r for r in rows}
assert b['new_02']['friction_mu']['value']<b['new_01']['friction_mu']['value']
assert b['glass_cup']['friction_mu']['value']<b['new_11']['friction_mu']['value']
assert b['005_tomato_soup_can']['friction_mu']['value']<b['new_09']['friction_mu']['value']
assert b['new_25']['softness']['whole_object_subjective_score_1_9']>b['new_31']['softness']['whole_object_subjective_score_1_9']
assert b['new_30']['softness']['whole_object_subjective_score_1_9']==b['new_31']['softness']['whole_object_subjective_score_1_9']
assert b['bread_kaiser']['softness']['whole_object_subjective_score_1_9']>b['015_peach']['softness']['whole_object_subjective_score_1_9']
assert all(not r['enabled'] for r in rows)
notes={'version':'nominal-review-1','enabled':False,'status':'review only; no simulation configuration or user acceptance',
 'warnings':['numeric midpoint is not known to be physically true; v3 ranges are often heuristic','same friction μ uses Genesis pair mapping; no XHand direct measurements',
 'softness score is ordinal, not a physical stiffness or FEM input','all damage force intervals including historical cone placeholder are artificial unvalidated scenarios; not measured physical thresholds',
 'all comparisons do not imply numeric precision; different damage criteria limit comparisons',
 'jelly mass and FEM volume held for geometry review'],
 'baseline':'docs/dataset_48_parameter_candidates_v3.json','objects':rows}
(DOC/'dataset_48_nominal_parameter_review_v1.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2)+'\n')

def code(level):return {'A':'较有依据','B':'较有依据','C':'估计','NA':'未设'}[level]
def mflag(r):
 if r['mass_g']['needs_geometry_review']:return '待查体积'
 return code(r['mass_g']['evidence_match'])
def muflag(r):return '★' if r['friction_mu']['relatively_supported'] else '估计'
def eflag(r):return '★' if r['softness']['relatively_supported_E'] else '估计'
def fflag(r):return '待定，占位' if r['damage']['is_previously_retracted_cone_placeholder'] else ('★同类工况' if r['damage']['evidence_match']=='B' else '低')
def markrange(a):return '–'.join(fmt(y) for y in a)
L=['# 48 个物体：具体值与相对排序（审阅稿）','',
'此表供用户微调，**未接入旧 16 个物体、旧模型或训练／测试；没有运行新实验**。尺寸沿用当前模型包围盒、尺度 1.0；质量取 v3 草案区间中点，供暂定参考。v3 的端点多数是估计：落在这个范围并不保证是真值，水果等尺寸、质量仍须联合看。果冻体积未核实，其质量标为待查。', '',
'摩擦给出一个指腹—物体接触对的有效系数，主要取 v3 范围中点；少数向同类实验锚点或用户已确认的相对关系调整。**★ 表示有相近材料／物体实验作锚点，不代表直接测得 XHand 的真实值或无需再调**。所有数字供审阅，至少保留一至两位小数只是计算表达，不是测量精度。', '',
'软硬分两列：轻压排序分数 1–9 为**主观顺序标签**；◇ 仅表示该物体参与了用户已判断的一组比较，并非其绝对分数已经验证，越大越容易出现可见变形，分数没有物理单位，不是 E，也不参与仿真；E 为已有候选范围的一个值，12 个软体是拟议 FEM 材料输入，刚体上的 E 只是背景，未设 E 的薄壳不能凭空补一个真实材料值。整体按压受几何和材料共同影响，因此排序不必与 E 完全一致。', '',
'损伤 F 是单个接触区域慢速法向力的历史合成讨论范围，不是实测破坏范围。★同类工况仅代表有相关实验，不证明范围正确。**脆筒没有可信阈值，表中 0.5–6 N 是已撤回的历史占位，仅方便比较，不是新的物理结论。**不同物体的“压伤、裂开、折痕”不同，跨物体的中点排序不是实测物理排序。', '',
'你确定的顺序已体现在点值：苹果 0.80 < 香蕉 0.85；玻璃杯 0.44 < 空塑料瓶 0.55；金属罐 0.45 < 纸盒 0.65。软硬标签按海绵 > 豆腐、果冻 ≈ 豆腐、小面包 > 桃子设置。以上只是待验证的同条件假设。', '',
'| 物体 | 尺寸 mm | 质量 g | 接触 μ | 轻压易变形 1–9 | E kPa | 损伤 F N | 判损类型 |',
'|---|---|---|---|---|---|---|---|']
for r in rows:
 E=r['softness']['young_modulus_kPa']; es='—' if E is None else fmt(E)+(' ★' if r['softness']['relatively_supported_E'] else '')+(' (背景)' if r['group']!='柔软可压缩' else '')
 L.append('| '+' | '.join([r['name'],'×'.join(fmt(x) for x in r['bbox_mm']),fmt(r['mass_g']['value'])+' '+mflag(r),fmt(r['friction_mu']['value'])+' '+muflag(r),str(r['softness']['whole_object_subjective_score_1_9'])+(' ◇' if r['softness']['includes_user_pairwise_judgment'] else ''),es,markrange(r['damage']['scenario_force_N'])+' '+fflag(r),r['damage']['criterion'].split('；')[-1]])+' |')

def sorted_list(title, items):
 groups=defaultdict(list)
 for val,name,flag in items:groups[val].append(name+flag)
 result=['',title,'']
 for v in sorted(groups):result.append('- **'+fmt(v)+'**：'+'、'.join(groups[v]))
 return result
L+=['','## 摩擦从小到大','', '★ 是相近实验锚点；没有 ★ 的点多为范围中点。两点非常接近时不要将小数差异理解成已知的真实顺序。']
L+=sorted_list('### 数值排序',[(r['friction_mu']['value'],r['name'],' ★' if r['friction_mu']['relatively_supported'] else '') for r in rows])
L+=['','## 整体按压：从不易变形到易变形','', '同一组内暂不排序。该顺序是用户体验和外形的假设；水果成熟度、纸杯壁厚及支撑位置均会影响比较。粗蛋卷、脆筒标为“不易弹性变形”不表示不易断裂。']
L+=sorted_list('### 主观排序',[(r['softness']['whole_object_subjective_score_1_9'],r['name'],'') for r in rows])
L+=['','## 12 个软体候选的材料模量从小到大','', '这只是拟议 FEM E 值的顺序，不是上述整物体按压顺序；★ 仅表示有类似材料样本实验支持。原来的面包取 v3 设定中点，并额外保留面包块 8–18 kPa 的文献参考，不能混为同一实物实测。']
L+=sorted_list('### FEM E 数值排序（kPa）',[(r['softness']['young_modulus_kPa'],r['name'],' ★' if r['softness']['relatively_supported_E'] else '') for r in rows if r['group']=='柔软可压缩'])
L+=['','## 损伤力：假设区间从小到大的讨论顺序','', '按区间中点机械排列，同中点的对象不排序。这是**未验证的合成标签假设**，与真实破坏力大小排序不等价；易碎物体和坚固物体的判据不同。★ 只有同类实验背景，不代表阈值验证。脆筒 † 为已撤回的历史占位。']
L+=sorted_list('### 假设区间中点（N）',[(r['damage']['interval_midpoint_N_for_review'],r['name'],' †' if r['damage']['is_previously_retracted_cone_placeholder'] else (' ★' if r['damage']['evidence_match']=='B' else '')) for r in rows])
L+=['','## 点值依据和待核实项','', '- 摩擦的 ★ 项是苹果、桃、番茄、玻璃、金属罐和木块的近似接触实验；纸盒、纸杯也有纸板—硅胶动摩擦资料，但其候选点是范围中点且实际覆膜状态未定。来源、方法和边界见 [v3 参数证据](dataset_48_parameter_candidates_v3.md) 与 [排序审阅单](dataset_48_parameter_ranking_review.md)。',
'- 海绵 E=39、豆腐 E=27 kPa 各自接近同类样本，但海绵整件更易压变形的用户判断不会自动决定两个 E 的大小；果冻与豆腐同组不代表 E 相等。',
'- 损伤 ★ 仅草莓压伤工况和鹅蛋平板破裂工况可对照，不能把它们的实验载荷直接当作 XHand 的局部阈值。坚固物体的区间尤其缺依据，不应为了确保出现损坏而调低。',
'- 香蕉 μ=0.85 已到 v3 候选上端；这是为了表达用户的相对判断，而不是已测量。若用户认为太高，应重新审查苹果和香蕉的共同候选范围，不能把该边界当硬物理约束。',
'- μ=1.15 桃、1.20 番茄超出旧仿真 0.5–0.9 的采样范围，因此其物理和仿真行为都尚未验证；不能用旧结果保证不会全部抓稳或全部滑落。',
'- 果冻质量是按可能不完整的 FEM 几何推算，暂不确定；橡胶鸭的中空结构、薄壳变形及数个杯子的实际碰撞仍待检查。',
'- 具体损伤定义和字段证据详见 [机器可读版本](dataset_48_nominal_parameter_review_v1.json)。所有设置 `enabled=false`，无任何采集器加载。','']
(DOC/'dataset_48_nominal_parameter_review_v1.md').write_text('\n'.join(L))
print('Wrote 48 rows, 3 value orderings, FEM E ordering; all disabled.')
