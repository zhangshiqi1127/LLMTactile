# 48 物体独立验证：复现方法

所有脚本只写指定的独立输出目录，不应覆盖旧训练数据或模型。运行前确认 CUDA 和项目 `.venv` 可用；结果是仿真诊断，不能替代现实测量。

## 刚体：重放旧目标力

```bash
.venv/bin/python scripts/verify_48_archived_force_replay.py \
  --id 018_plum --out outputs/risk_mvp/dataset48_parameter_pilot_v2/replay_example
```

旧记录是 30 Hz 目标力，插值到 60 Hz；手指关节仍闭环控制，不是关节轨迹的逐帧回放。脚本读取已存的旧成功样本选择结果，复现前需保留 `dataset48_parameter_pilot_v2/replay/<id>.json` 和旧 trace。输出目录中同名结果已存在时会报错，换一个目录即可。

调整目标力并保留新质量和摩擦：

```bash
.venv/bin/python scripts/verify_48_force_sweep.py \
  --id 018_plum --out outputs/risk_mvp/dataset48_parameter_pilot_v2/sweep_example
```

参数保护器 `scripts/dataset48_parameter_guard.py` 在每次恢复快照后设置并读回质量及三指末端与物体的接触系数。当前实现也设置机器人其他部位的摩擦；如需仅改指尖，可参考 `verify_48_contact_scope.py` 并检查其他部位接触。

## 软体

`scripts/verify_48_soft_legacy_replay_more.py` 和 `scripts/verify_48_soft_batch_replay.py` 可以重跑旧面包实例，后者保留原 12 环境的力目标和随机偏移。单环境与整批的统一抬升时间可能不同。运行条件、历史记录和输出分别保存在每次试验的 `summary.json` 与 `comparison.json`；不可认为重跑得到的关节运动和历史轨迹完全相同。

```bash
.venv/bin/python scripts/verify_48_soft_batch_replay.py \
  --id bread_braid --out-root outputs/risk_mvp/dataset48_parameter_pilot_v2/batch_example
```

可用 `--instance` 和 `--env` 一起指定某条旧样本。肉桂卷没有旧的力阈值安全成功样本，脚本会明确选择“抓住但触发旧虚拟损伤”的样本。

果冻数值试验和参数记录见 `outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_*`。`scripts/verify_48_soft_inversion.py` 每 5 个控制周期采样四面体的有向体积；未采样的时间仍可能翻转。

`scripts/check_48_neohookean_implicit.py` 在当前版本下是**预期失败的兼容性探针**，原因是稳定 Neo-Hookean 隐式梯度未实现。`scripts/check_48_neohookean_explicit.py` 仅检查极短、无手接触的显式步进，不构成抓取或长期稳定性验证。

## 更新汇总

```bash
.venv/bin/python scripts/audit_48_soft_damage_traces.py
.venv/bin/python scripts/audit_48_soft_reproduction.py
.venv/bin/python scripts/audit_48_legacy_trace_match.py
.venv/bin/python scripts/render_48_jelly_stability.py
.venv/bin/python scripts/render_48_validation_status.py
.venv/bin/python scripts/record_48_validation_provenance.py
.venv/bin/python scripts/report_48_parameter_pilot_v2.py
```

哈希记录反映生成时的文件，不证明旧实验当时使用完全相同的运行环境。旧软体记录中的 `safe_success` 与单独记录的应变阈值标记并非同一判据。

## 新参数的姿态与力度初筛

结果及判据见 [姿态和力度搜索](dataset_48_parameter_search_v1.md)。以下命令使用新的空目录；既有输出不会覆盖。旧对象围绕历史快照的掌心偏移搜索，新对象从默认姿态开始。

```bash
.venv/bin/python scripts/search_48_rigid_pose_force.py \
  --id new_02 --grid-mm 7.5 --forces 0.5 1 1.5 \
  --out outputs/risk_mvp/dataset48_parameter_search_v1/example_apple

.venv/bin/python scripts/search_48_rigid_pose_force.py \
  --id new_10 --nonconvex --grid-mm 7.5 --forces 0.5 1 1.5 \
  --out outputs/risk_mvp/dataset48_parameter_search_v1/example_tube
```

`--nonconvex` 强制将预检表面分解为多个凸碰撞部件，仅用于独立试验；需要检查空腔、壁厚及物体惯量，不产生可压瘪的薄壁。按目标接触系数设置软体时，固定手部耦合摩擦为 0.8，软体参数为 `目标系数² / 0.8`。果冻的细网格检查可通过环境变量 `DATASET48_AUDIT_EVERY=1` 逐个 60 Hz 控制周期采样，仍不检查所有物理子步。

## 后续碰撞和网格诊断

结果和限制见 [后续独立诊断](dataset_48_parameter_diagnostics_v1.md)。下列输出目录必须为空或不存在；先保留源碰撞件及生成的 `assemblies`。URDF 使用当前工作区的绝对网格路径，搬迁后应重新生成或更新路径。

```bash
.venv/bin/python scripts/search_48_rigid_pose_force.py \
  --id new_02 --yaw-deg 45 --center-mm -7.5 0 0 --grid-mm 2.5 --forces 2.5 3 3.5 \
  --out outputs/risk_mvp/dataset48_parameter_diagnostics_v1/example_apple

.venv/bin/python scripts/search_48_rigid_pose_force.py \
  --id new_22 --compound-urdf outputs/risk_mvp/dataset48_parameter_diagnostics_v1/assemblies/new_22/assembly.urdf \
  --compound-detail --audit-only --forces 1 \
  --out outputs/risk_mvp/dataset48_parameter_diagnostics_v1/example_case_audit

DATASET48_AUDIT_EVERY=1 .venv/bin/python scripts/verify_48_soft_inversion.py \
  --shape dataset48:new_32_smooth --E 35000 --nu .35 --mass-kg .0275 --mu 1.0125 --hand-mu .8 \
  --force-sweep .5 1 1.5 --offset -.0075 .005 -.0075 --no-render \
  --out outputs/risk_mvp/dataset48_parameter_diagnostics_v1/example_stress_ball

DATASET48_AUDIT_EVERY=1 .venv/bin/python scripts/verify_48_soft_refined_tet.py \
  --shape dataset48:new_30_smooth32 --E 35000 --nu .35 --mass-kg .218 --mu .35 --hand-mu .35 \
  --force-sweep 1.5 2.5 3.5 --offset -.015 .005 -.0075 --close-max-s 6 --close-speed .15 --press-gain .01 --no-render \
  --out outputs/risk_mvp/dataset48_parameter_diagnostics_v1/example_jelly_refined

.venv/bin/python scripts/diagnose_48_soft_direct_impulse.py \
  --shape dataset48:new_27 --E 85000 --nu .35 --mass-kg .0725 --mu .968 --hand-mu .8 --force-N 3.5 \
  --offset -.015 .005 -.015 --grid 0 --no-render \
  --out outputs/risk_mvp/dataset48_parameter_diagnostics_v1/example_cupcake_direct
```

`verify_48_soft_refined_tet.py` 仅在本进程为果冻设置 `nobisect=False` 和 `mindihedral=20`，不会改源资产；普通 `summary.json` 不包含这两个包裹脚本参数。`DATASET48_USE_DIRECT=1` 是仿真真值控制对照，不等于已具备真机传感能力。

如需逐物理步检查果冻，可把上面的 `verify_48_soft_refined_tet.py` 替换为 `verify_48_soft_jelly_substeps.py`，并设置 `DATASET48_SUBSTEP_ENV=2`；结果以初始网格为参考、只覆盖所选环境。与果冻原始时间步对比时，应同时记录时间步、完整力度批次及是否使用细化网格。

```bash
.venv/bin/python scripts/audit_48_search_outputs.py
.venv/bin/python scripts/report_48_parameter_search_v1.py
.venv/bin/python scripts/render_48_validation_status.py
```

批量初筛分别由 `run_48_convex_expansion_search.py`、`run_48_nonconvex_expansion_search.py` 和 `run_48_soft_expansion_search.py` 启动，已存在目录不会覆盖。餐盒和金属文具盒含多个源碰撞部件，不自动合并。运行进度和失败原因保存在相应的 `*_progress.json` 与日志中。
