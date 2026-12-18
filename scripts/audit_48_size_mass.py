"""Read-only review of draft masses against current visual model dimensions.

Derived values are rough estimates and remain separate from all simulator settings.
"""
from pathlib import Path
import json
import trimesh
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs'
rows=json.loads((DOC/'dataset_48_nominal_parameter_review_v1.json').read_text())['objects']
v3={o['id']:o for o in json.loads((DOC/'dataset_48_parameter_candidates_v3.json').read_text())['objects']}
by={o['id']:o for o in rows}

def mesh_info(rid):
 scene=trimesh.load(ROOT/v3[rid]['geometry_path'],force='scene',process=False)
 meshes=[]
 for node in scene.graph.nodes_geometry:
  transform,key=scene.graph[node];m=scene.geometry[key].copy();m.apply_transform(transform);meshes.append(m)
 combined=trimesh.util.concatenate(meshes)
 processed=trimesh.Trimesh(vertices=combined.vertices,faces=combined.faces,process=True)
 return {'welded_watertight':bool(processed.is_watertight),'winding_consistent':bool(processed.is_winding_consistent),
         'signed_volume_cm3':round(abs(float(processed.volume))*1e6,2),
         'convex_hull_volume_cm3':round(float(processed.convex_hull.volume)*1e6,2)}
ids=['012_strawberry','015_peach','goose_egg_lying','new_30']
meshes={i:mesh_info(i) for i in ids}
assert meshes['012_strawberry']['welded_watertight'] and meshes['015_peach']['welded_watertight']
assert not meshes['new_30']['welded_watertight']
# Approximate reference density from individual research samples, not population bounds.
ref={
 '012_strawberry':{'rho_g_cm3':0.896,'basis':'某组 110 个草莓样本的平均密度约 0.896 g/cm³','url':'https://cris.unibo.it/retrieve/3e82ad58-c684-466b-92f6-be8e471915d9/j.jfoodeng.2018.03.030.pdf#page=7'},
 '015_peach':{'rho_g_cm3':1.00,'basis':'另一组桃样本的平均真密度约 1.00 g/cm³','url':'https://www.mdpi.com/2304-8158/14/14/2521'},
 'goose_egg_lying':{'rho_g_cm3':1.11,'basis':'研究中不同品种鹅蛋平均比重约 1.11–1.12 g/cm³','url':'https://vetmed.agriculturejournals.cz/pdfs/vet/2021/10/04.pdf'},
}
flags={}
for rid in ref:
 m=by[rid]['mass_g']['value'];info=meshes[rid]
 volume=info['signed_volume_cm3'] if info['welded_watertight'] else info['convex_hull_volume_cm3']
 flags[rid]={'name':by[rid]['name'],'current_mass_g':m,'volume_cm3':volume,
   'volume_method':'视觉网格焊接后闭合体积' if info['welded_watertight'] else '凸包体积（外形体积的上界）',
   'current_effective_density_g_cm3':round(m/volume,3),
   'reference_density_g_cm3':ref[rid]['rho_g_cm3'],
   'sample_density_times_volume_g':round(volume*ref[rid]['rho_g_cm3'],1),
   'interpretation':'近似估算，品种、外形、叶片和模型体积均影响；非实测质量',
   'reference_url':ref[rid]['url'],'changed':False}
flags['new_30']={'name':'大果冻','current_mass_g':by['new_30']['mass_g']['value'],
 'visual_mesh_watertight':False,'visual_mesh_signed_volume_cm3_unreliable':meshes['new_30']['signed_volume_cm3'],
 'visual_convex_hull_volume_cm3':meshes['new_30']['convex_hull_volume_cm3'],
 'fem_candidate_volume_cm3':round(v3['new_30']['candidate_fem_volume_m3']*1e6,2),
 'interpretation':'开放视觉网格的有符号体积不可当真实体积；FEM 候选体积与视觉外形需先比对，故不据此确定质量',
 'reference_url':'https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0022112019006967/resource/name/S0022112019006967sup010.pdf','changed':False}
sanity=[('纸杯比空金属马克杯轻','paper_cup','new_23'),('泡沫块比木块轻','061_foam_brick','new_19'),('空塑料瓶比装满汤的罐头轻','new_11','005_tomato_soup_can'),('解压泡沫球比木块轻','new_32','new_19')]
checks=[{'claim':label,'first_g':by[a]['mass_g']['value'],'second_g':by[b]['mass_g']['value'],'passed':by[a]['mass_g']['value']<by[b]['mass_g']['value']} for label,a,b in sanity]
assert all(c['passed'] for c in checks)
assert len(rows)==48 and len(by)==48
content={'scope':'documentation review only; no asset, parameter or old simulation change',
 'parameters_input':'docs/dataset_48_nominal_parameter_review_v1.json','n_objects':48,
 'mass_review_status':'current draft values retained; discrepancies and conditional alternatives require review','flags':flags,'sanity_checks':checks,
 'objects':[{'id':r['id'],'name':r['name'],'group':r['group'],'dimensions_mm':r['bbox_mm'],'mass_g':r['mass_g']['value'],'status':'需复核' if r['id'] in flags else '无明显反常（未实测）'} for r in rows]}
(DOC/'dataset_48_size_mass_review_v1.json').write_text(json.dumps(content,ensure_ascii=False,indent=2)+'\n')
def fmt(v):return str(int(v)) if float(v).is_integer() else f'{v:g}'
L=['# 48 个物体：同尺度外形与质量检查','',
'所有图片按同一正交相机与相同尺寸比例绘制，物体使用 [参数审阅表](dataset_48_nominal_parameter_review_v1.md) 中的当前模型和质量候选；每张图内的 XHand 相同，均为项目右手 URDF 的**关节零位**，并排不是抓取姿态。物体可绕竖直轴旋转以露出长边；标注的 XYZ 是原朝向轴对齐包围盒，不是抓取宽度。', '',
'右手模型零位的 XYZ 包围盒约 **64.1×209.1×206.5 mm**，宽度包含展开的拇指；不应将其当成手掌宽或最大抓取开口。所有图的 100 mm 标尺和左右视图均用同一缩放。粗蛋卷因倾斜而包围盒较宽，卷身主直径约 17 mm，不能把 38 mm 的横向包围盒当成卷径。比较外形不能单独证明抓取可行，用户确认后才能定下希望采用的尺寸。', '',
'- [全部 48 个物体总览](../docs_figs/dataset_48_equal_scale_v1/00_all_48_overview.png)',
'- [局部易损：12 个](../docs_figs/dataset_48_equal_scale_v1/01_local.png)',
'- [薄壁与脆弱结构：12 个](../docs_figs/dataset_48_equal_scale_v1/02_fragile.png)',
'- [坚固物体：12 个](../docs_figs/dataset_48_equal_scale_v1/03_rigid.png)',
'- [柔软可压缩：12 个](../docs_figs/dataset_48_equal_scale_v1/04_soft.png)', '',
'## 重量检查结论','',
'已对 48 个质量候选做常识与外形一致性检查。没有发现“空纸杯比金属马克杯重”等明显的跨物体颠倒：纸杯 9 g、空金属马克杯 150 g；泡沫块 35 g、木块 450 g；空塑料瓶 22.5 g、装满汤的罐头 350 g。这些比较并不能证明其他具体值准确。', '',
'以下四项与当前几何的匹配值得处理；数字是样本密度与网格体积得到的**条件估计**，不是实物称重：','',
'| 物体 | 当前候选 | 网格体积与对照 | 如保留当前尺寸的参考值 |', '|---|---:|---|---|']
for i in ['012_strawberry','015_peach','goose_egg_lying']:
 a=flags[i]; rr=ref[i]
 density_note=f"当前隐含 {a['current_effective_density_g_cm3']:.2f} g/cm³；{rr['basis']}"
 L.append(f"| {a['name']} | {fmt(a['current_mass_g'])} g | {a['volume_method']}约 {a['volume_cm3']:.1f} cm³；{density_note}。[参考]({rr['url']}) | 约 **{round(a['sample_density_times_volume_g'])} g**；仅按样本密度×该体积估算 |")
a=flags['new_30']
L.append(f"| 果冻 | {fmt(a['current_mass_g'])} g | FEM 候选约 {a['fem_candidate_volume_cm3']:.1f} cm³；原视觉网格未闭合，不能可靠计算实心体积。 | **待核对网格**；不根据开放网格的体积直接定重量 |")
L+=['',
'草莓和桃子的视觉网格经顶点合并后闭合，其体积可用于上述粗查；鹅蛋视觉网格未闭合，122.0 cm³ 是凸包体积，其真实外形体积不会大于该凸包，具体仍取决于网格准确性。参考密度是文献样品，不是所有品种的范围。上述参考质量均保留为建议，没有覆盖旧候选或仿真配置。', '',
'当前尺寸和质量之间还存在一些可解释的差异，例如真实水果品种、内部空腔和外形尺度不同。对其余物体，本次没有发现明显违反常识的重量关系；这不是对 44 个数值的逐个物理标定。水果是鲜果假设，塑料瓶为空瓶，汤罐有内容物，解压球按 PU 泡沫球。', '',
'## 48 项当前值','', '| 物体 | 当前模型包围盒 mm | 当前质量候选 g | 检查 |','|---|---|---:|---|']
for r in rows:
 status='需复核' if r['id'] in flags else '无明显反常（未实测）'
 L.append('| '+' | '.join([r['name'],'×'.join(fmt(x) for x in r['bbox_mm']),fmt(r['mass_g']['value']),status])+' |')
L+=['','数据文件：[机器可读结果](dataset_48_size_mass_review_v1.json)；绘图与检查为离线网格分析，未进行抓取实验。','']
(DOC/'dataset_48_size_mass_review_v1.md').write_text('\n'.join(L))
print('saved; flagged=',[(f['name'],f['current_mass_g'],f.get('sample_density_times_volume_g')) for f in flags.values()])
