#!/usr/bin/env python3
"""Write a concise human-readable source reconstruction report."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs'
d = json.loads((DOCS/'dataset_48_source_reconstruction_v1.json').read_text())
old = {x['id']: x for x in json.loads((DOCS/'dataset_48_nominal_parameter_review_v9.json').read_text())['objects']}
objects = d['objects']
lines = [
    '# 48 个物体：来源优先重构 v1', '',
    '**状态：独立候选、未接入运行时，未做真实标定或抓取验证。**机器可读清单：[JSON](dataset_48_source_reconstruction_v1.json)。按用户要求沿用 v9 损伤力候选；其他无来源字段为 `null`。', '',
    'Squash [类别原始表](squash_class_properties_v1.csv)、[官方数据页](https://cave.cs.columbia.edu/repository/Squash/downloads)、[论文](https://arxiv.org/html/2610.11221)。作者声明可使用并要求署名。其 v1 发布类别统计值，不发布每个实例的物性测量；下表不是实例配对真值。', '',
    '## Squash 果蔬候选', '',
    '12 类中每类下载全部可用仿真表面，从闭合网格中选择体积最接近该类统计体积的实例；并没有假设这就是该实例的实测质量。质量、E、GelSight 摩擦均为类别值，ρ 也是类别值，不能同时强行当作该网格的质量与密度。', '',
    '| 物体 | 扫描实例 | 外包围盒 mm | 质量 g（类别） | E kPa（类别） | μ（类别/GelSight） | 体积与类别差 |',
    '|---|---|---|---:|---:|---:|---:|',
]
for x in objects:
    g=x['geometry']
    if 'instance_id' not in g: continue
    lines.append(f"| {x['name']} | {g['instance_id']} | {' × '.join(str(round(v,1)) for v in g['bbox_mm'])} | {x['mass_g']['value']:g} | {x['young_modulus_kPa']['value']:.2f} | {x['reference_contact_friction']['value']:.3f} | {100*g['class_volume_relative_diff']:.1f}% |")
lines += ['', '数据说明：', '',
          '- E 是作者根据压缩与接触模型得到的类别估计；论文仿真使用 ν=0.48，属于假设。E 与 ν 的具体对应条件仍需核实。',
          '- μ 是与 GelSight Mini 接触、使用 Amontons 模型得到的参考值；不是 XHand 的测量值。表中另保留 Bowden–Tabor 摩擦和界面剪切强度；后者不是物体破坏阈值。',
          '- 12 个官方仿真表面通过闭合、一致绕向和正体积检查；与对应网页扫描的包围盒最大差约 2.67%（草莓），边界最大绝对差约 0.66 mm。网页预览的 Draco 网格需解码。12 个表面均已四面体化，单元正体积和整体体积静态检查通过；尚未做 Genesis 动态或视觉—碰撞完整对齐检查。',
          '- 这 12 类在旧设置中按刚体处理；若要使用 E，还需要软体表征和检查，不能只改数值。', '',
          '## 软体材料', '',
          '恢复 SoftVTBench 相应糕点材料参数，使用当前闭合网格体积 × 借用密度得到候选质量。几何和来源糕点并非同一资产，属于跨物体借用，不是实测。', '',
          '| 物体 | 所借材料 | E：旧 → 新 kPa | ν | ρ kg/m³ | 质量：旧 → 新 g |',
          '|---|---|---:|---:|---:|---:|']
materials={'bread_cinnamon_roll':'pastry001','bread_braid':'pastry003','bread_kaiser':'pastry011','bread_sesame_ring':'pastry005','new_27':'pastry009'}
for x in objects:
    if x['id'] not in materials: continue
    previous=old[x['id']]
    lines.append(f"| {x['name']} | {materials[x['id']]} | {previous['softness']['young_modulus_kPa']:g} → {x['young_modulus_kPa']['value']:g} | {x['poisson_ratio']['value']:g} | {x['density_kg_m3']['value']:g} | {previous['mass_g']['value']:g} → {x['mass_g']['value']:.2f} |")
lines += ['', '[材料源代码](https://github.com/TuojingAI/SoftVTBench/blob/main/tools/bake_eval_asset_materials.py)另给软体材料统一设置了 PhysX 动态摩擦 1.5，已记录为源模拟器材料参数；不能直接当成 XHand 或 Genesis 的有效接触摩擦。原文形变阈值不是实测破坏力。', '',
          '## 其他已恢复的来源值', '',
          '- **金属文具盒**：改用原尺度 USD、131.1 g；原来源说明质量来自 VLM 估计，钢表面静／动摩擦 0.6／0.45 来自材料表，均非 XHand 实测。',
          '- **塑料餐盒**：改用原尺度 USD（约 238 × 245 × 82 mm）及 72.3 g，质量同样为 VLM 估计。它比先前 15 cm 缩小版大，是否适合 XHand 要重新验证；不能把 72.3 g 塞回缩小版。钢表面静／动摩擦为 0.35／0.28。',
          '- **YCB**：番茄汤罐 349 g、网球 58 g、金枪鱼罐 171 g、小食品盒 97 g、马克杯 118 g；食品盒的尺寸记录和当前扫描存在差异，需核对版本。泡沫块的不同资料给出 28 g 和 59 g，暂不选值。', '',
          '## 使用边界', '',
          '- 数据表中的 XHand 接触摩擦仍留空；48 个损伤力区间按用户要求沿用 v9，经人工判断、未经实物破坏验证，且没有接入运行时。更换外形或尺度后需复核。其他缺少可靠来源的参数留空，不能把它当作可直接训练的完整配置。',
          '- 对果蔬分别采用类别质量及类别密度会和具体网格体积产生不一致；装配时需要选择质量或密度为主并据实际网格计算另一个。',
          '- 原始 USD 在 Genesis 中曾通过构建检查，但碰撞、关节及质量的运行语义未验证。源物理参数的存在不保证与真机一致。',
          '- 原始扫描与仿真网格存于 `risk_mvp/assets/expansion_48/squash_v1/`，该目录被 Git 忽略；选择和下载清单、哈希也在此目录。', '',
          '## 复现', '',
          '`download_squash_reconstruction_v1.py` → `download_squash_sim_meshes_v1.py`（再加 `--all-instances`）→ `select_squash_reconstruction_v1.py` → `prepare_squash_reconstruction_v1.py` → `inspect_squash_sim_meshes_v1.py` → `tetrahedralize_squash_reconstruction_v1.py` → `build_48_source_reconstruction_v1.py` → 本脚本。使用项目 `.venv/bin/python` 执行。', '']
(DOCS/'dataset_48_source_reconstruction_v1.md').write_text('\n'.join(lines))
print('Wrote', DOCS/'dataset_48_source_reconstruction_v1.md')
