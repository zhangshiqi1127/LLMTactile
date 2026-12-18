"""Build a provenance-aware 48-object parameter and preflight inventory."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_48_build import records,OUT
from risk_mvp.objects import CATALOG,CATEGORIES
from risk_mvp.soft_collect import material

OLD_NAMES={'012_strawberry':'草莓','015_peach':'桃子','014_lemon':'柠檬','018_plum':'李子',
 'paper_cup':'纸杯','glass_cup':'玻璃杯','teacup':'陶瓷茶杯','lightbulb':'灯泡',
 '056_tennis_ball':'网球','061_foam_brick':'泡沫块','005_tomato_soup_can':'番茄汤罐头',
 'goose_egg_lying':'鹅蛋（横放）','bread_cinnamon_roll':'肉桂卷','bread_braid':'编织面包',
 'bread_kaiser':'凯撒面包','bread_sesame_ring':'芝麻面包圈'}
GROUP={'local':'局部易损','fragile':'薄壁与脆弱结构','hard':'坚固物体','deformable':'柔软可压缩'}
# Measured YCB reference instances, not automatically assigned to these new simulation assets.
YCB_REFERENCE={'new_01':(66,'塑料水果'), 'new_02':(68,'塑料水果'), 'new_03':(47,'塑料水果'),
               'new_05':(49,'塑料水果'), 'new_17':(171,'YCB 原实例'),
               'new_18':(97,'YCB 原实例'), 'new_19':(729,'原实例；本模型已缩小'),
               'new_23':(118,'YCB 原实例')}

def main():
    build_rows=json.loads((OUT/'genesis_builds.json').read_text())
    for row in build_rows:
        row['mode']='rigid mesh scene.build; Genesis performs and resets one internal warm-up step'
    (OUT/'genesis_builds.json').write_text(json.dumps(build_rows,ensure_ascii=False,indent=2)+'\n')
    builds={x['id']:x for x in build_rows}
    meshes={x['id']:x for x in json.loads((OUT/'mesh_audit.json').read_text())}
    femfile=OUT/'genesis_fem_builds.json'
    fem={x['id']:x for x in json.loads(femfile.read_text())} if femfile.exists() else {}
    new={f"new_{Path(o['prepared_visual_path']).parent.name}":o for o in json.loads((ROOT/'docs/dataset_48_selection.json').read_text())['objects']}
    inventory=[]
    for rec in records():
        rid=rec['id']; old=rec['kind']=='existing'; soft=rid.startswith('bread_')
        m=meshes[rid]; b=builds[rid]
        entry=dict(id=rid, name=OLD_NAMES.get(rid,new.get(rid,{}).get('name')),
          group=GROUP.get(rec['group'],rec['group']), kind=rec['kind'], geometry_path=str(Path(rec['path']).relative_to(ROOT)),
          dimensions_mm=m.get('size_xyz_mm'), dimensions_status='geometry bounding box; not real-object measurement',
          mesh_audit=m, genesis_rigid_build=b['status'], genesis_fem_build=fem.get(rid,{}).get('status'),
          elasticity=None, friction=None, mass_g=None, damage=None)
        if old and not soft:
            c=CATALOG[rid]; interval=CATEGORIES[c['category']]
            entry.update(mass_g=dict(value=round(c['mass_kg']*1000,3),status='existing simulation nominal; instance may be randomized',source='risk_mvp/objects.py CATALOG'),
              friction=dict(value=0.8,status='existing Genesis base, not measured; may vary by instance',source='risk_mvp/scene.py'),
              damage=dict(range_N=list(interval),status='existing hand-set category prior; not measured damage, region and instance vary',source='risk_mvp/objects.py CATEGORIES'))
        elif soft:
            mat=material(rid)
            entry.update(elasticity=dict(E_Pa=mat['E'],nu=mat['nu'],density_kg_m3=mat['rho'],
                        status='transferred SoftVTBench simulated pastry values; not measurements of this bread',source='risk_mvp/soft_collect.py; configs/v1/softvtbench_materials.json'),
                friction=dict(value=.8,status='existing soft_grasp default; not measured',source='risk_mvp/soft_grasp.py'),
                damage=dict(range_N=[3.5,11],status='synthetic per-instance thumb-force threshold correlated with E, clipped; not measured',source='risk_mvp/soft_collect.py'))
        else:
            n=new[rid]
            entry.update(visual_source=n['source'],visual_limitations=n['limitations'],
                         size_provenance='prepared visual model; may be rescaled, not measured in hand')
            if rid in YCB_REFERENCE:
                value,comment=YCB_REFERENCE[rid]
                entry['external_reference_mass']=dict(value_g=value,scope=comment,
                    status='measured reference instance; not assigned to new simulation or target real counterpart',
                    source='https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf#page=82')
        inventory.append(entry)
    path=ROOT/'docs/dataset_48_readiness.json'
    path.write_text(json.dumps({'scope':'48 objects; Genesis build includes one internal warm-up step and resets; no grasp experiments',
                                'objects':inventory},ensure_ascii=False,indent=2)+'\n')
    lines=['# 48 个物体：资产、参数与导入检查','',
      '本表用于准备，不代表完成物理标定。尺寸是当前视觉网格的轴对齐包围盒，随朝向变化；粗蛋卷斜放时的包围盒宽度不等于卷的直径。旧配置中的质量、摩擦与损伤范围是仿真设置而非已证实的实物值。新增物体未建立项目物理参数，标记为“待测／待定”。','',
      '详细来源见 [32 个新增资产筛查](dataset_48_asset_screening.md)、[视觉整理](dataset_48_visual_preparation.md) 和 [机器可读清单](dataset_48_readiness.json)；[48 物体状态图](../docs_figs/dataset_48_readiness.png)、[32 个新增物体外观](../docs_figs/dataset_48_appearance_v1.png)。','',
      '## 逐物体参数','',
      '| 编号 | 类别／物体 | 视觉包围盒 mm | 质量 g | 摩擦 | 弹性／密度 kg/m³ | 损伤阈值 |',
      '|---|---|---|---|---|---|---|']
    for x in inventory:
        sz=' × '.join(f'{a:g}' for a in x['dimensions_mm']) if x['dimensions_mm'] else '检查失败'
        mass=f"{x['mass_g']['value']:g}（旧设定）" if x['mass_g'] else '待测／待定'
        if x.get('external_reference_mass'):
            q=x['external_reference_mass'];mass+=f"；{q['value_g']:g}（{q['scope']}）"
        fr=f"{x['friction']['value']:g}（旧基值）" if x['friction'] else '待测／待定'
        e=x['elasticity']; el=f"E={e['E_Pa']/1000:g} kPa，ν={e['nu']:g}，ρ={e['density_kg_m3']:g}（迁移设置）" if e else '待测／待定'
        dmg=x['damage']; threshold=(f"{dmg['range_N'][0]:g}–{dmg['range_N'][1]:g} N（合成）" if dmg else '待测／待定')
        lines.append(f"| {x['id']} | {x['group']}／{x['name']} | {sz} | {mass} | {fr} | {el} | {threshold} |")
    lines += ['', '### 数值如何理解','',
      '- 旧 12 个非面包物体的质量来自 `risk_mvp/objects.py`；它们是目录名义值，具体实例可能随机变化，YCB 水果的原始实物是塑料水果，不代表新鲜果肉。旧刚体的基准摩擦系数 0.8 是 Genesis 设置，不是手指—物体的实测接触对参数。',
      '- 旧 4 个面包的 E、ν、ρ 是按 `soft_collect.py` 从 SoftVTBench 糕点仿真配置迁移而来，实例还会随机扰动；质量由体网格体积乘密度得到而非固定值。不等于该 Objaverse 物体的实测物性，也不代表其他软体的物性。E 是材料模型输入，不能直接等同于探针测得的 N/m 接触刚度。',
      '- 非面包损伤范围是人工设定的类别层强度范围；实际区域阈值还取决于实例／区域。面包 3.5–11 N 是合成的拇指持续受力阈值截断范围，按人为公式与 E 相关，不是实验验证的破坏力。',
      '- 新增资产的几何缩放、颜色和体网格候选不赋予质量、摩擦、弹性或损伤阈值；不要把外观相似的资料自动填成对应实物真值。',
      '', '## 可用的外部参考','',
      '- [YCB 原始物体表，第 67–68 页](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/Archive/EECS-2016-142.pdf)：番茄汤罐头 349 g，金枪鱼罐头 171 g，果冻粉盒 97 g，马克杯 118 g，木块 729 g。这些是 YCB 原实例参考值；缩小后的木块和不同包装、内容物都不能直接沿用。其香蕉 66 g、苹果 68 g 等是塑料模型的重量，不是新鲜水果重量。[YCB 官方物体列表](https://www.ycbbenchmarks.com/object-set/)明确写为塑料水果。',
      '- [DeliGrasp 实物表](https://deligrasp.github.io/assets/dg.pdf)：空纸杯样本约 75 mm、3.6 g；与此处旧设定的 10 g 并非同一实物。论文的 Fmin 是估计的最小抓稳力，不是物体损伤阈值。',
      '- [PokeFlex 实物属性表](https://pokeflex-dataset.github.io/)：海绵样本 220×120×61 mm、28 g，估计接触刚度 1045 N/m；毛绒玩偶也给出了实例质量、尺寸与拟合刚度。其尺寸和材料与本数据集不同，只可参考测量方法与量纲，N/m 不能直接当 E，亦不是损伤阈值。数据申请与许可限制另见[资产清单](dataset_48_asset_inventory.md)。',
      '- [How Firm Should a Grasp Be?](https://arxiv.org/html/2610.11221v1) 的 Squash 数据测量水果和蔬菜的质量、弹性及接触摩擦；附录介绍多位置滑移试验，同时拟合摩擦系数和界面剪切强度。它的 GelSight 接触界面和模型与 XHand 不同，不能将该设置直接当本项目接触对数值；数据独立下载入口尚未核实。',
      '- [草莓压伤研究](https://www.jstage.jst.go.jp/article/ecb/60/2/60_137/_pdf) 用直径 15 mm 的探头、100 mm/min 速度在果实赤道加载至 7 N，观察到内部组织压伤；该载荷是论文试验条件，不是通用损伤阈值。其载荷、探头和品种都不同于项目当前的合成 0.5–2 N 区间，后者需重新论证。',
      '- [SoftVTBench](https://softvtbench.github.io/) 的耐受指标是每个仿真物体校准的变形容限；不能直接换算为真实物体破坏力。受限资产目录不应下载或分发，代码和模型资产许可应分别核查。',
      '', '## 静态网格与 Genesis 场景构建','',
      '刚体检查对每个源外形单独使用 `gs.morphs.Mesh(..., convexify=True)` 和 `scene.build()`；软体在此步骤也暂作刚体测试，所以并不证明 FEM 可用。另列的 FEM 检查使用独立生成的封闭近似表面和占位材料，仅验证构建。**Genesis 的 `scene.build()` 内部会执行一次编译预热步进并重置状态**；脚本没有额外调用 `scene.step()`，没有抓取实验。',
      '', '| 物体 | 场景构建（刚体模式） | 焊接后闭合 | 碰撞／体网格候选 | FEM 构建 |', '|---|---|---|---|---|']
    for x in inventory:
        m=x['mesh_audit']; state={'pass':'通过','fail':'失败','timeout':'超时'}.get(x['genesis_rigid_build'],'未运行')
        wat={'True':'是','False':'否'}.get(str(m.get('welded_watertight')),'未知')
        typ=m.get('candidate_type',m.get('error','无'))
        ct={'single convex hull; approximate, removes concavities; contact fidelity unverified':'单凸包（近似）',
            'nonconvex surface only; cavity preserved; dynamic solver compatibility unverified':'非凸表面（候选）',
            'voxel-filled solid FEM surface; loses holes and internal structure':'实体化表面 + 四面体候选'}.get(typ,typ)
        if m.get('tetrahedra'): ct+=f"，{m['tetrahedra']} 个四面体"
        fems={'pass':'通过','fail':'失败','timeout':'超时'}.get(x['genesis_fem_build'],'—')
        lines.append(f"| {x['id']} {x['name']} | {state} | {wat} | {ct} | {fems} |")
    lines += ['', '### 局限与后续','',
       '- 凸包会填平凹陷，非凸表面仅保留原几何中已有的凹腔，可能不闭合、没有壁厚；纸杯、杯把、纸筒、脆筒等不能仅靠单凸包代表。候选碰撞和模拟器实际动态碰撞仍须后续选择与验证；导入成功不代表局部接触准确。',
       '- 餐盒和金属文具盒的原始 USD 各含两个碰撞组件，已按视觉副本的缩放与坐标另存 `preflight_v1/meshes/new_12/usd_collision_parts/` 和 `new_22/usd_collision_parts/`。它们是源碰撞网格，不是最终凸分解，也没有迁移关节；餐盒原本的盖与盒不应误认为单一完整物体。',
       '- FEM 场景使用与现有 `soft_grasp.py` 一致的隐式求解器和线性协旋模型；占位材料不用于真实参数判断。本地默认显式求解器下该材料在编译阶段报未实现，应使用隐式设置或另行验证材料模型。',
       '- 软体候选按现有面包流程体素填充、平滑并四面体化，是均匀实心近似。毛绒填充物、海绵孔隙、蛋糕多层、空心橡胶鸭等结构和材料没有建模；面包圈的孔洞也可能被填。网格可用不代表真实变形或损伤。',
       '- 12 组四面体候选已单独核对正体积、与候选表面的包围盒一致性和总体积一致性；这不检查单元质量、接触效果或变形精度，详见 `preflight_v1/tetrahedra_verification.json`。',
       '- 原始视觉和下载资产未被覆盖；结果位于 `risk_mvp/assets/expansion_48/preflight_v1/`，该目录被 Git 忽略，需另行打包备份。每项日志及 JSON 中的路径可追溯。具体真实对应物与测量建议见 [真机清单](dataset_48_real_objects.md)。',
       '- 当前损伤标签与材料参数存在人为耦合，未来评价需避免把仿真中人为设置的关系当成真实泛化。数据集仍需真实测量、合适的损伤定义与独立物体划分。', '']
    (ROOT/'docs/dataset_48_readiness.md').write_text('\n'.join(lines))
    print('wrote',path,'and docs/dataset_48_readiness.md')
    print('builds',Counter(x['genesis_rigid_build'] for x in inventory),'fem',Counter(x['genesis_fem_build'] for x in inventory if x['id'] in fem))

if __name__=='__main__':main()
