"""Create a review-only v2 of 48-object physical parameter candidates.

No simulator or training code loads these files. Run from the repository root.
Sources describe examples, not measurements of these particular assets or XHand.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs'
v1 = json.loads((DOC / 'dataset_48_parameter_candidates_v1.json').read_text())
audit = {x['id']: x for x in json.loads((DOC / 'dataset_48_parameter_evidence_v2.json').read_text())['objects']}
S = {
 'glass_spec': ['玻璃杯 60×103 mm，164 g', 'https://www.okcandle.com/products/tempered-water-glass-glass-tumbler.html'],
 'glass_spec_2': ['玻璃杯最大径 60.8 mm、高 100 mm，168±10 g', 'https://bengalglass.com/tableware.php'],
 'tea_spec': ['陶瓷茶杯 75×75×60 mm，155 g', 'https://pm.loveramics.com/pp/pro-tea_en_pp_landscape.pdf#page=13'],
 'bulb_size': ['A60 灯泡直径 60 mm、高 110 mm', 'https://www.assets.signify.com/is/content/Signify/Assets/philips-lighting/netherlands/20220102-led-lampen-en-buizen-led-ballonlampen.pdf#page=14'],
 'bulb_mass': ['另一款 A60 LED 灯泡 40 g，材质与具体灯型待匹配', 'https://d.otto.de/files/ad271efb-4129-41fd-8b95-f362556146e8.pdf#page=3'],
 'goose_egg': ['鹅蛋样本 126.15–215.35 g，均值 163.69 g', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4788625/'],
 'goose_specific': ['不同品种鹅蛋长 80.3–86.7 mm、宽 53.8–57 mm、质量 154.5–192.3 g（均值）', 'https://agriculturejournals.cz/artkey/vet-202110-0004_estimation-of-the-external-quality-characteristics-of-goose-eggs-of-known-breadth-and-length.php'],
 'kaiser': ['全烤迷你凯撒面包 35±3 g，直径 80±5 mm、高 35±5 mm', 'https://shop.driesen.biz/image/pdf/nl/2103506.pdf'],
 'cinnamon': ['迷你肉桂卷 45 g 为冷冻生坯，烤后质量会变', 'https://www.kohberg.com/products-solutions/core-products/soft-dough/mini-cinnamon-roll/'],
 'bread_catalog': ['迷你小面包／凯撒面包 35 g、直径约 70–80 mm，部分需再烤', 'https://orizonwest.be/wp-content/uploads/2026/01/Diversifoods-Catalogus-BELUX-2025.03.pdf#page=62'],
 'plush': ['毛绒兔长 110、宽 90、高 150 mm，65 g', 'https://www.uni-toys.de/en/floppy-eared-rabbit-beige-15-cm-height-plush-bunny-bh162a25-b'],
 'cake': ['单包装海绵蛋糕 50 g，形状与杯子蛋糕不完全相同', 'https://www.garden.com.hk/en/product/mainland/user/cake/sponge-cake/'],
 'bottle': ['150 ml HDPE 瓶 20 g、盖 3 g；不含洗护液', 'https://plasware.com/product/shampoo-bottle/112274191'],
 'eggplant': ['特定茄子鲜果长度 160–220 mm、直径 85–110 mm', 'https://bgbrisbane.com.au/wp-content/uploads/2016/12/Eggplant.pdf'],
 'strawberry': ['研究中草莓大小及质量随品种变化，引用范围 5.26–35 g', 'https://www.mdpi.com/2311-7524/11/11/1281'],
 'banana': ['多种食用香蕉样本带皮鲜果质量约 95–129 g，品种与状态不同', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4252470/'],
 'tofu_density': ['受试豆腐密度 1.02–1.07 g/cm³；配方不同', 'https://ir.canterbury.ac.nz/server/api/core/bitstreams/bd7c148a-834b-4cbe-a412-deb87737bf16/content#page=171'],
 'gel_density': ['明胶水凝胶密度约 1009–1043 kg/m³，浓度相关，非所有食用果冻', 'https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0022112019006967/resource/name/S0022112019006967sup010.pdf'],
 'soft_ball': ['70 mm PU 泡沫解压球 25 g', 'https://www.preseli.ie/datasheet.php?product_id=1441#page=1'],
 'silicone_glass': ['某硅胶指尖与玻璃瓶、塑料托盘静摩擦分别约 0.44、0.41', 'https://www.sciencedirect.com/science/article/abs/pii/S092188902500315X'],
 'silicone_friction': ['硅橡胶—钢、纸板、木材等动摩擦数据，依赖接触压力及牌号', 'https://link.springer.com/content/pdf/10.1007/s11012-023-01719-5.pdf#page=8'],
 'apple_silicone': ['苹果—硅胶垫最大静摩擦约 0.8', 'https://www.mdpi.com/2077-0472/12/11/1802'],
 'peach_silicone': ['桃—硅胶静摩擦约 1.044–1.328，两个载荷及速度', 'https://ijabe.org/index.php/ijabe/article/download/7901/pdf/30480#page=6'],
 'tomato_silicone': ['番茄—Dragon Skin 30 静摩擦 1.41；研究还报告特定设计的非破坏夹持力 11.13 N，不等于 XHand 单指阈值', 'https://ijabe.org/index.php/ijabe/article/download/6672/pdf/24399#page=11'],
 'fruit_modulus': ['猕猴桃、苹果、桃、梨整果平板表观模量 720、360、290、360 kPa；屈服／破裂另有表', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12294237/'],
 'food_modulus': ['草莓、小番茄、青椒样本 E 29.55、410.3、166 kPa，每种一次', 'https://www.mdpi.com/2304-8158/12/22/4062'],
 'bread_modulus': ['50 mm 面包块平板压缩 E 8–18 kPa；与整面包仿真设定不同', 'https://academic.oup.com/view-large/484337088'],
 'softvt': ['SoftVTBench 旧面包模型为仿真设定', 'https://softvtbench.github.io/'],
 'tofu_modulus': ['两种豆腐样本由剪切模量换算 E 约 26.53、27.08 kPa', 'https://www.nature.com/articles/s41538-024-00330-6'],
 'foam_modulus': ['指定 PU 海绵样本压缩模量约 39 kPa', 'https://www.mdpi.com/2079-4991/10/12/2365'],
 'gel_modulus': ['2–8% 食品明胶凝胶数据集，配方、变形方式决定模量', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8479625/'],
 'strawberry_damage': ['草莓 15 mm 探头、100 mm/min、7 N 压伤工况', 'https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf'],
 'tofu_force': ['豆腐条剪切实验平均峰值约 886–1337 gf，不是指尖压碎阈值', 'https://www.stablemicrosystems.com/blog/2021/tofu-texture/'],
 'goose_break': ['鹅蛋平板短轴破裂均值 74.169 N，长轴 105.319 N，接触条件非指腹', 'https://www.scielo.br/j/rbca/a/4JqwQZCVgppHgzCW3zK4tQr/?lang=en'],
 'cone_force': ['特定配方威化脆筒用 50 mm 圆柱压头、10 mm/min，压缩峰值 8.28–21.66 N；不一定是首次破裂力', 'https://www.sciencedirect.com/science/article/pii/S240584402300347X'],
 'ycb': ['YCB 标称实物物品表；外形、内容物和缩放需匹配', 'https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf#page=82'],
 'itf': ['常见 Type 1/2 网球质量 56.0–59.4 g、直径 65.4–68.6 mm', 'https://m.itftennis.com/media/4421/2021-rules-of-tennis-english.pdf#page=22'],
 'cup_spec': ['单壁纸杯产品示例，质量与口径、高度相关', 'https://cupernican.com/paper-cups/8-oz-single-wall/'],
 'pet_spec': ['500 ml PET 成品瓶 172×73 mm、22±1 g', 'https://caledcontainers.com.au/wp-content/uploads/2025/11/PET500M2.pdf'],
 'plastic_cup': ['9 oz 塑料杯产品上口 90、底 53、高 77 mm，8.5 g', 'https://variabox.com/wp-content/uploads/2024/04/variabox-catalogue-202404.pdf#page=11'],
 'pot_spec': ['塑料花盆样本 90×90×90 mm、43 g', 'https://www.elho.com/en/products/jazz-round-mini/jazz-round-mini-9cm-living-black/'],
 'pencil_holder': ['塑料笔筒兼花盆样本 70×70×90 mm、40 g', 'https://meekestrade.com/en/products/2022383-elami-bloempot-kunststof-blauw-9-cm'],
 'wafer_spec': ['空威化卷样本直径 26 mm、2.6 g；另有脆筒质量样本', 'https://lekorna.com/en/products/b2b'],
 'sponge_spec': ['厨房海绵产品 110×70×15 mm 18 g、96×57×15 mm 7 g，材质与层数不同', 'https://pub-mediabox-storage.rxweb-prd.com/exhibitor/document/exh-3fd23f8c-e36a-4294-afa6-1c3d905b6e1d/1d70d8c6-aed7-4233-970d-b745ce47d19b.pdf#page=6'],
 'duck_spec': ['PVC 玩具鸭 73×66×64 mm，35 g', 'https://www.igopromo.ie/INTERSHOP/web/WFS/IGOPOST-IE-Site/en_IE/-/EUR/ViewProductPDF-Generate?ProductSKU=30083801#page=1'],
 'fruit_bg': ['FDA 水果单份量参考；部分是可食部分而非整果', 'https://www.fda.gov/food/food-labeling-nutrition/raw-fruits-poster-text-version-accessible-version'],
 'veg_bg': ['FDA 蔬菜单份量参考；需确认整果或可食部分', 'https://www.fda.gov/food/food-labeling-nutrition/nutrition-information-raw-vegetables'],
 'wood_density': ['USDA 木材密度参考，木材材种、含水率与结构需匹配', 'https://research.fs.usda.gov/download/treesearch/5914.pdf'],
}
# Only changed proposals are listed: all other v1 intervals are explicitly retained.
MASS = {'015_peach':[80,230], 'goose_egg_lying':[120,220], 'new_14':[2.5,12],
        'new_24':[35,180], 'new_25':[4,20], 'new_30':[65,72],
        'new_31':[245,257], 'new_32':[20,35]}
MU = {'015_peach':[0.4,1.4], 'new_06':[0.3,1.5]}
E = {'new_04':[40,800]}
MSRC = {'glass_cup':['glass_spec','glass_spec_2'], 'teacup':['tea_spec'], 'lightbulb':['bulb_size','bulb_mass'],
        'goose_egg_lying':['goose_egg','goose_specific'], 'bread_cinnamon_roll':['cinnamon'], 'bread_kaiser':['kaiser','bread_catalog'],
        'new_01':['banana'], 'new_07':['eggplant'], '012_strawberry':['strawberry'], 'new_21':['bottle'],
        'new_27':['cake'], 'new_28':['plush'], 'new_30':['gel_density'], 'new_31':['tofu_density'], 'new_32':['soft_ball'],
        'paper_cup':['cup_spec'], '056_tennis_ball':['itf','ycb'], '061_foam_brick':['ycb'], '005_tomato_soup_can':['ycb'],
        'new_11':['pet_spec'], 'new_13':['plastic_cup'], 'new_14':['wafer_spec'], 'new_15':['wafer_spec'],
        'new_16':['pot_spec'], 'new_17':['ycb'], 'new_18':['ycb'], 'new_19':['wood_density'],
        'new_23':['ycb'], 'new_24':['pencil_holder'], 'new_25':['sponge_spec'], 'new_29':['duck_spec'],
        **{k:['fruit_bg'] for k in ['014_lemon','018_plum','new_02','new_03','new_04','new_05']},
        **{k:['veg_bg'] for k in ['new_06','new_08']}}
FRIC = {'015_peach':['peach_silicone'], 'new_02':['apple_silicone'], 'new_06':['tomato_silicone'],
        'glass_cup':['silicone_glass'], 'new_12':['silicone_glass'],
        **{k:['silicone_friction'] for k in ['paper_cup','new_09','new_10','new_19','005_tomato_soup_can','new_17','new_22','new_23']}}
ELASTIC = {'015_peach':['fruit_modulus'], 'new_02':['fruit_modulus'], 'new_04':['fruit_modulus'], 'new_05':['fruit_modulus'],
           '012_strawberry':['food_modulus'], 'new_06':['food_modulus'], 'new_08':['food_modulus'],
           'new_25':['foam_modulus'], 'new_26':['foam_modulus'], 'new_30':['gel_modulus'], 'new_31':['tofu_modulus'],
           **{k:['softvt','bread_modulus'] for k in ['bread_cinnamon_roll','bread_braid','bread_kaiser','bread_sesame_ring']}}
DAMAGE = {'012_strawberry':['strawberry_damage'], '015_peach':['fruit_modulus'], 'new_02':['fruit_modulus'],
          'new_04':['fruit_modulus'], 'new_05':['fruit_modulus'], 'new_06':['tomato_silicone'], 'new_31':['tofu_force'], 'goose_egg_lying':['goose_break'], 'new_15':['cone_force']}
# Original reference keys remain inherited as background; field links above are explicit.
out=[]
for old in v1['objects']:
    i=old['id']; a=audit[i]; o=copy.deepcopy(old)
    o['size_suggestion']={'baseline_uniform_scale':1.0,'sampling_range':None,
      'status':'review-only baseline bbox; no measured physical size distribution; choose target before scaling'}
    for key,mapping in [('mass_g',MASS),('friction_mu',MU)]:
        if i in mapping:o[key]['range']=mapping[i]
    if i in E:o['stiffness']['young_modulus_kPa_range']=E[i]
    o['mass_g'].pop('source_keys', None)
    o['friction_mu'].pop('reference_keys', None)
    o['stiffness'].pop('reference_keys', None)
    o['damage_force_N'].pop('reference_keys', None)
    o['mass_g']['field_evidence_ids']=MSRC.get(i,[])
    o['mass_g']['v2_evidence_match']=('类别背景，可能为可食部分，不是模型实测' if set(MSRC.get(i,[])) & {'fruit_bg','veg_bg'} else '相关样本／材料证据；与模型及内容物仍须核对' if MSRC.get(i) else a['dimension_mass_evidence'])
    if i=='new_30':o['mass_g']['v2_basis']='FEM volume 66.172 cm³ × example gelatin-gel density 1.009–1.043 g/cm³ ≈ 66.8–69.0 g; 65–72 g is rounded heuristic.'
    elif i=='new_31':o['mass_g']['v2_basis']='FEM volume 240.335 cm³ × sample tofu density 1.02–1.07 g/cm³ ≈ 245.1–257.2 g; rounded heuristic; same geometry only.'
    elif i=='new_32':o['mass_g']['v2_basis']='Assume 70 mm PU foam ball, not gel-filled; example 25 g; interval is proposed.'
    else:o['mass_g']['v2_basis']='retained v1 prior or rounded candidate; source describes comparable instance, not endpoint proof'
    o['friction_mu']['field_evidence_ids']=FRIC.get(i,[])
    o['friction_mu']['status']='review-only effective hand-object pair candidate, uncalibrated; not directly measured XHand friction'
    o['stiffness']['field_evidence_ids']=ELASTIC.get(i,[])
    o['damage_force_N']['field_evidence_ids']=DAMAGE.get(i,[])
    o['damage_force_N']['status']='unvalidated synthetic stress-test prior retained from v1; not measured threshold or physical ground truth'
    o['damage_force_N']['distribution']='undecided; no implied uniform physical distribution'
    o['damage_force_N']['enabled']=False
    v=o.get('candidate_fem_volume_m3')
    o['density_kg_m3_derived_from_candidate_volume']=([round(m/1000/v,1) for m in o['mass_g']['range']] if v else None)
    o['needs_user_review']=True;o['enabled']=False
    out.append(o)
assert len(out)==48 and len({o['id'] for o in out})==48
assert all(o['mass_g']['range'][0] <= o['mass_g']['range'][1] and o['friction_mu']['range'][0] <= o['friction_mu']['range'][1] for o in out)
assert all(x in S for o in out for key in ['mass_g','friction_mu','stiffness','damage_force_N'] for x in o[key]['field_evidence_ids'])
output={'version':'review-v2','purpose':'standalone candidate ranges; never loaded by training or simulation',
 'status':'not calibrated; not approved; not executable configuration', 'units':'bbox mm, mass g, pair friction dimensionless, E kPa, force N',
 'warning':'All endpoints are judgment calls, not measured distributions. References are samples and need not match XHand, object or load conditions.',
 'new_sources':{k:{'description':v[0],'url':v[1]} for k,v in S.items()},'inherited_background_sources':v1['sources'],'objects':out}
(DOC/'dataset_48_parameter_candidates_v2.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')

def fmt(r):return '—' if r is None else '–'.join(str(x) for x in r)
def refs(ids):return '、'.join(f'[{x}](#{x})' for x in ids) if ids else '未有匹配值'
lines=['# 48 个物体：独立参数候选 v2（待审阅）','','本表为独立草案，不接入旧 16、模型、仿真、训练或测试。每行端点是研究用初步假设，不是实物范围、测量置信区间或已验证分布。尺寸为当前资产包围盒，暂固定 1.0 倍；质量范围用于备选实物，**不能未经一致性检查对同一几何独立随机采样**。各参数的资料标签只代表相关样本或背景，不证明区间端点。', '',
'本轮变化：桃 80–230 g；鹅蛋 120–220 g；空卷 2.5–12 g；笔筒 35–180 g；厨房海绵 4–20 g；明胶果冻 65–72 g；豆腐 245–257 g；假设 PU 泡沫解压球 20–35 g。桃、番茄的摩擦上限放宽；猕猴桃整果表观 E 上限扩至 800 kPa。其余数值沿用 v1 草案，**沿用不意味着已经验证**。', '',
'新候选的果冻与豆腐质量按当前 FEM 体积和类似样品密度计算；范围随材质不同变化。软解压球明确按 PU 泡沫球假设；改成凝胶填充需重新定质量、弹性和表面摩擦。用户讨论选择对象时可据此比较，不代表现在已经选定真实型号。', '',
'摩擦是唯一的指腹—物体有效接触对候选。苹果／桃／番茄有硅胶近似接触实验；钢、纸板、木等有硅橡胶对接面实验；玻璃和塑料有硅胶指尖试验。其他大多为弱类比或经验假设。动／静摩擦和不同硅胶牌号不可当成 XHand 的实测值；某些 μ 可以大于 1。旧轨迹只作仿真可行量级基线，不反推出真实参数。', '',
'E 对刚体物体只描述软硬，不在当前刚体求解中产生变形；纸、空壳、毛绒、橡胶鸭不能仅凭均匀实体 E 模拟其结构。E=— 表示尚未设可用模量。损伤 F 仍为 v1 的未标定合成情景，按单接触区域慢速法向力定义，与旧面包按拇指力的实现不完全相同；对坚固物体不应为了生成损坏而将这些值视为真实阈值，后续也可以选不判损坏。参考实验可能为压伤、切割或整果屈服，不等同阈值。', '',
'质量和尺寸的新增核对：玻璃杯示例约 60×103 mm、164 g；陶瓷茶杯 75×75×60 mm、155 g；灯泡示例约 60×110 mm，另一 A60 样品 40 g；鹅蛋研究样本 126–215 g；迷你凯撒面包示例 35±3 g、直径 80±5 mm；15 cm 毛绒兔示例 65 g。具体型号和当前模型仍有差异。已有 YCB、网球、纸杯、塑料瓶等来源详见 [证据补查 v2](dataset_48_parameter_evidence_v2.md)。', '',
'**证据等级**：每格资料有链接的是对应属性的相似样本或设定，并非当前物体实测；“未有匹配值”不等于真实数值为零。以前 v1 将许多背景来源同时挂到摩擦／损伤的做法不足，v2 新增按字段记录的来源。', '',
'| 物体 | 模型尺寸 mm | 质量 g / 样品证据 | 指腹接触对 μ / 样品证据 | E kPa / 样品证据 | 损伤 F N / 相关实验 |',
'|---|---|---|---|---|---|']
for o in out:
    m=o['mass_g']; f=o['friction_mu']; e=o['stiffness']; d=o['damage_force_N']
    lines.append('| '+' | '.join([o['name'],'×'.join(str(x) for x in o['size_xyz_mm']),fmt(m['range'])+' / '+refs(m['field_evidence_ids']),fmt(f['range'])+' / '+refs(f['field_evidence_ids']),fmt(e['young_modulus_kPa_range'])+' / '+refs(e['field_evidence_ids']),fmt(d['range'])+' / '+refs(d['field_evidence_ids'])])+' |')
lines += ['', '## 来源与条件', '', '下列新资料的样本、条件与关联对象如上；原有资料见 [v1](dataset_48_parameter_candidates_v1.md) 与 [证据补查 v2](dataset_48_parameter_evidence_v2.md)。', '']
for k,(description,url) in S.items():lines.append(f'- <a id="{k}"></a> **{k}**：{description}。[来源]({url})')
lines += ['', '## 尚未解决与后续核对', '', '- 大部分物体没有 XHand 接触摩擦实测；没有关联链接的对象，当前摩擦仅保留 v1 经验范围。要先确认指腹接触层牌号和干湿表面，再讨论实物排序。',
'- 鹅蛋平板压缩破裂均值按短／长轴分别约 74／105 N；脆筒在 50 mm 压头下的压缩峰值 8.28–21.66 N，超出 v1 的 0.5–6 N。工况和首次破裂判据均不同，不能直接覆盖 v1，但须优先复核。玻璃、瓷器、纸筒、脆卷、薄盒及弹性薄壳的破坏力缺少匹配指尖条件；对应 F 均为未验证合成假设。坚固物体是否判损坏须按任务和手的实际能力决定。',
'- 原有 v1 的参考来源在质量一栏可能是通用背景；字段链接为空时不要误解为没有任何参考，应结合证据补查 v2 查看。体网格体积与视觉外形不完全一致的对象需要再核对。',
'- 真正接入前必须单独验证刚体接触与 FEM 接触的系数映射、实际滑落及接触力定义；不改变旧配置、不提前运行抓取实验。', '']
(DOC/'dataset_48_parameter_candidates_v2.md').write_text('\n'.join(lines))
print('Wrote v2 JSON and Markdown for',len(out),'objects; old files unchanged.')
