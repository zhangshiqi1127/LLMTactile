#!/usr/bin/env python3
"""Readable object-by-object source and replacement review."""
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
d=json.loads((ROOT/'docs/dataset_48_source_reconstruction_v2.json').read_text())
rows=d['objects']; counts=Counter(x['audit_decision'] for x in rows)
lines=['# 48 个物体：参数来源与替换筛查 v2','',
       '**独立候选，未接入现有训练或测试。**[机器可读清单](dataset_48_source_reconstruction_v2.json)；[上一版来源和 12 个 Squash 候选](dataset_48_source_reconstruction_v1.md)。','',
       f"本轮决策：保留原 19；补齐仿真来源 {counts['补齐（仿真来源）']}；直接列入替换候选 {counts['替换候选（仿真来源）']}；补查 {counts['补查']}；优先寻找替换 {counts['优先寻找替换']}。后两类仍未找到确认可用的完整匹配资产。",'',
       '这些数量仅是资产及参数来源筛查，不等于运行通过或真实物性准确。所有旧损伤力区间沿用，但替换物体后需重新检查阈值。XHand 接触摩擦字段仍空：下面的 μ 是**来源模拟器中的材料／几何参数**或特定接触材料对，需按 Genesis 规则适配。','',
       '## 逐物体清单','',
       '| 物体（* 为被替换后的候选） | 大类 | 决策 | 依据或下一步 |',
       '|---|---|---|---|']
for x in rows:
    label=x['name']+(' *' if 'replaces_name' in x else '')
    lines.append(f"| {label} | {x['group']} | {x['audit_decision']} | {x['audit_reason']} |")
lines += ['', '## 本轮补齐和替换的数值','',
          '| 原对象 → 候选 | 参数 | 来源及局限 |', '|---|---|---|']
for x in rows:
    if x['audit_decision'] not in ('补齐（仿真来源）','替换候选（仿真来源）') and x['id']!='new_30':continue
    name=x.get('replaces_name',x['name'])
    if 'replaces_name' in x:name+=' → '+x['name']
    mass=x['mass_g']; m=f"{mass['value']:.2f} g" if mass else '未填'
    m=m.replace('.00 g',' g')
    if x.get('source_simulation_material_friction'):
        mu=x['source_simulation_material_friction'];kind='材料摩擦'
    else:
        mu=x['reference_contact_friction'];kind='源摩擦'
    val=mu['value'] if mu else None
    details=f"{m}；{kind} μ={val:g}" if val is not None else m
    if x.get('young_modulus_kPa'):
        details+=f"；E={x['young_modulus_kPa']['value']:g} kPa；ν={x['poisson_ratio']['value']:g}；ρ={x['density_kg_m3']['value']:g} kg/m³"
    source=mu['source'] if mu else (mass['source'] if mass else '')
    lines.append(f"| {name} | {details} | [来源]({source})；{x['audit_reason']} |")
lines += ['', '## 关键来源及取舍','',
          '- **[PRL Assets 的 YCB-V 模型](https://github.com/personalrobotics/prl_assets/tree/5838b06bcb287633d86326920bf3647e90ba4b38/src/prl_assets/objects/ycbv)**：4 个原 YCB 物体、泡沫块及饼干盒的模型在本机 MuJoCo 成功编译；质量与摩擦与各自 MJCF 一致。摩擦是作者仿真估计，非与 XHand 接触的实测值。泡沫块按源刚体模型处理。PRL 代码 MIT，YCB 扫描 CC BY 4.0；随下载保存两者许可。',
          '- **[dm_control 网球](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/dog.xml)**：半径 30 mm、质量 56 g、MuJoCo 滑动摩擦 0.5；独立提取后的原参数模型在 MuJoCo 成功编译，纹理和 Apache-2.0 许可已保存。它替换原 YCB 的网球实例，不改变对象类别。',
          '- **[ProjectSim](https://huggingface.co/datasets/projectsim/simready-assets)**：洗发水瓶与陶瓷马克杯已下载完整 USD 包，验证 USD 打开和实际包围盒；质量为 VLM 估计或材料密度计算，摩擦来自材料表。源引擎为 PhysX，尚未验证 Genesis 动力学。乙醇瓶也已下载，但它不能证明是空水瓶，作为备选。CC BY 4.0，需署名 projectsim by Kaedim。',
          '- **[NeDO-Web-Sim 通用软体预设](https://github.com/scottstts/NeDO-Web-Sim/blob/574f9d99c3f1283480f7e383a054dbe2345ba957/src/core/types.ts)**：将泡沫预设借给海绵和解压球；果冻预设列入补查。预设是通用软件模拟配置，并不是同一物体配套数据集或实测依据，证据弱于配套资产。按当前网格体积计算质量；对应 FEM 网格通过已有正体积静态检查，但尚未以新参数动态验证。',
          '- **[DefGraspSim](https://arxiv.org/abs/2203.11274)**：论文提供 E、ν、ρ、摩擦组合，但官方 34 物体资产下载链接存在访问限制；不能声称已取得或任意将材料组视为日常物体的对应参数。',
          '- **[DeformableGym](https://github.com/dfki-ric/deformable_gym)**：本地已有枕头体网格与软体示例设置，但原几何过大，缩放后质量及抓取尚未确定，故未强行替换毛绒兔。',
          '- **[Genesis 纸杯抓取示例](https://huggingface.co/datasets/Genesis-Intelligence/functional-grasp-demos)**：存在两个纸杯案例，回放给物体每个刚体链接质量 50 g，并给整个场景统一设置摩擦 5.0。作者数据卡未显示明确许可证；参数适配和许可核实前只列备选。',
          '- **[PokeFlex](https://pokeflex-dataset.github.io/)**：纸卷、海绵和毛绒物体有质量、几何及按压数据，完整数据须机构邮箱申请；其 N/m 刚度不能直接作为 E。', '',
          '## 文件和验证','',
          '- 下载文件在 `risk_mvp/assets/expansion_48/` 下 `prl_assets_v1`、`projectsim_reconstruction_v2`、`dm_control_tennis_v1`、`nedo_presets_v1`；这些目录被 Git 忽略，需另行备份。文件及许可证保持在各目录。',
          '- PRL 7 个 YCB 源模型（含作为木块备选的模型）和 dm_control 网球完成原 MuJoCo 编译；其中金枪鱼罐完成 Genesis CPU 场景构建，但 Genesis 提示扭转摩擦未启用，且把源求解器时间常数从 0.004 调为 0.02。3 个 ProjectSim USD 完成打开、包围盒与元数据读取；两种泡沫及果冻现有体网格通过正体积和总体积静态核查。尚未运行新材料的 Genesis 抓取或实时物理验证。',
          '- 复现脚本：`import_prl_reconstruction_v2.py`、`download_projectsim_reconstruction_v2.py`、`import_nedo_material_presets_v2.py`、`build_48_source_reconstruction_v2.py`、`report_48_source_reconstruction_v2.py`。','']
(ROOT/'docs/dataset_48_source_reconstruction_v2.md').write_text('\n'.join(lines))
print('wrote v2 report',dict(counts))
