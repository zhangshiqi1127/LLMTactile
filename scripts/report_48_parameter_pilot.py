#!/usr/bin/env python3
"""Write a review report from independent pilot artifacts; no simulation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1'
DOC=ROOT/'docs/dataset_48_parameter_pilot_v1.md'
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
def read(p):return json.loads((OUT/p).read_text())
def nf(v,d=1):return f'{v:.{d}f}'
objects=[read('glass_cup.json'),read('018_plum.json'),read('005_tomato_soup_can.json')]
glass=[read(p) for p in ('glass_cup_first_valid_console_copy.json','glass_cup.json','glass_cup_repeat1.json','glass_cup_repeat2.json')]
press=read('static_compression.json'); jelly=read('jelly_solid_candidate/audit.json')
soft1=read('cupcake/summary.json');soft2=read('cupcake_pose2/summary.json')
assert len(soft1['runs'])==2 and len(soft2['runs'])==1
assert all('envs' in run for run in soft1['runs']+soft2['runs'])
assert 'BUILD_OK' in (OUT/'jelly_solid_candidate/genesis_build.log').read_text()
data=np.load(OUT/'cupcake_pose2/grasp_E8e+04.npz')
trial=soft2['runs'][0]['envs'][2]
assert trial['success'] and len(data['fn'])>0
trial_peak=float(data['fn'][:,2,:].max())

fig,axs=plt.subplots(1,3,figsize=(16.5,4.8))
for i,g in enumerate(glass):
    for j,(r,c) in enumerate(zip(g['rows'],['#d45b39','#347fab'])):
        axs[0].scatter(i+(.12 if j else -.12),r['slip_max_mm'],c=c,s=55,label=('μ=0.44' if j==0 else 'μ=0.80') if i==0 else None)
axs[0].set(xlabel='同一抓取姿态的不同运行',ylabel='物体相对手腕最大位移 / mm',title='玻璃杯：摩擦与相对位移')
axs[0].set_xticks(range(4),['首次*','重复 1','重复 2','重复 3']);axs[0].legend()
pc=next(r for r in press if r['id']=='new_27');bread=next(r for r in press if r['id']=='bread_kaiser')
vals=[pc['force_N_by_E_kPa']['42.5'],pc['force_N_by_E_kPa']['85.0'],bread['force_N_by_E_kPa']['100.0']]
axs[1].bar(range(3),vals,color=['#c9a76a','#da8152','#789fb6'])
axs[1].set_xticks(range(3),['蛋糕\n42.5 kPa','蛋糕\n85 kPa','面包\n100 kPa'])
axs[1].set(ylabel='1 mm 位移反力 / N',title='静态近似：压入反力')
for i,x in enumerate(vals):axs[1].text(i,x+.04,f'{x:.2f}',ha='center')
for j,(run,color) in enumerate([(soft1['runs'][1],'#d38a52'),(soft2['runs'][0],'#448ea1')]):
    positions=np.arange(3)+(j-.5)*.32
    axs[2].bar(positions,[e['lifted_mm'] for e in run['envs']],width=.32,color=color,
               label=('姿态 1（1/2/3 N）' if j==0 else '姿态 2（2.5/3/3.5 N）'))
axs[2].axhline(35,color='#666',ls='--',lw=1,label='高度条件 35 mm')
axs[2].set_xticks(range(3),['低','中','高']);axs[2].set(xlabel='每个姿态下从低到高的指力目标',ylabel='最终抬升 / mm',title='85 kPa 蛋糕：姿态与抓力')
axs[2].legend(fontsize=8)
fig.suptitle('48 物体独立参数试验：诊断结果，不是统计成功率',fontsize=15)
fig.text(.02,.01,'* 首次玻璃杯结果根据终端输出保留；静态按压各对象接触节点不同，不能作为实物标定。',fontsize=9)
fig.tight_layout(rect=(0,.035,1,.94));fig.savefig(OUT/'pilot_overview.png',dpi=140)

lines=[
'# 48 物体参数独立验证：第一轮', '',
'2026-12-09。用户指定杯子蛋糕的 E 从 42.5 调至 **85 kPa**，其余参数不变；见 [v8 候选表](dataset_48_nominal_parameter_review_v8.md)。本轮使用独立目录和实验脚本，没有接入旧数据集、模型或训练配置。', '',
'[结果图](../outputs/risk_mvp/dataset48_parameter_pilot_v1/pilot_overview.png) · [果冻截面对照](../outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_sections.png)', '',
'## 1. 重置会恢复摩擦：必须先处理', '',
'当前代码里 `collect.py` 在运行试验前设置摩擦，而 `run_trial` 会调用 `restore()`，后者又调用 `scene.reset()`；本次在当前 Genesis 版本中实测，重置会恢复物体的摩擦比例。以玻璃杯为例，设定目标 μ=0.44 时，对应物体比例 0.55，重置后变回 1.00（基准 0.8），重置后再次设置才回到 0.55。独立脚本读回了三个指尖与物体的基准系数、比例，按当前接触组合规则检查结果为 0.44 和 0.80。[读回记录](../outputs/risk_mvp/dataset48_parameter_pilot_v1/glass_cup_contact_mu_probe.json)。', '',
'**影响**：如果按当前代码顺序直接设置后重置，记录的候选摩擦与场景实际使用值可能不一致；本轮已在隔离脚本中重置后重新设置。旧轨迹是否受同一问题影响取决于生成时的代码和 Genesis 版本，不能仅凭本次测试断言；需核查版本与日志，旧模型尚未修改。', '',
'进一步比对：旧 `collect/012_strawberry.jsonl` 的文件时间是 2026-11-25 21:01（+08），此前最近提交 `5a2cefb` 的采集路径已有“设置摩擦→运行试验→重置”顺序，所含 Genesis 源码也将 `friction_ratio` 纳入状态；`collect_v2/glass_cup.jsonl` 文件时间为 2026-12-04 19:57，此前最近提交 `ef606a8` 同样存在该顺序。这加强了复核必要性，但文件时间不等于实际采集完成时间，且工作区、运行环境和未提交改动未知，不能据此断定两批数据的实际摩擦。', '',
'## 2. 刚体：XHand 抓取与接触力', '',
'每个条件使用同一个旧抓取快照、v8 质量和固定控制器；每次比较 v8 摩擦与 0.80。判定为“抓住”只依据现有抬升及接触条件，不代表完全无滑移。损伤阈值设为极大值以隔离滑落：报告的接触力不是实际损伤检测。以下是各条件一次诊断，不能当作成功率或物理真实性验证。', '',
'| 物体 | 候选 μ | 质量 g | 候选：抓住 / 抬升 mm / 相对位移 mm | μ=0.80：抓住 / 抬升 mm / 相对位移 mm |', '|---|---:|---:|---|---|']
for ob in objects:
    x,y=ob['rows'];r=lambda z:('是' if z['held'] else '否')+' / '+nf(z['lifted_mm'])+' / '+nf(z['slip_max_mm'])
    lines.append(f"| {ob['name']} | {x['mu_requested']:.2f} | {nf(x['mass_g'])} | {r(x)} | {r(y)} |")
lines.extend(['',
'- 玻璃杯补做了相同条件的重复：μ=0.44 的四次有效运行中第一次抓住但最大相对位移约 16.2 mm，另外三次没有满足抬升条件；μ=0.80 四次均满足。第一次完整文件被后续输出覆盖，已如实从终端记录重建关键数字（缺原始轨迹）；重复运行也跨过脚本增加读回检查的版本，差异原因尚未隔离。四次使用同一姿态，不是独立样本或成功率估计。',
'- 李子与罐头在两种摩擦下均未抓住，且分配器可行比例约 6.7%；所用旧姿态、目标质量和保守的摩擦估计可能共同导致失败，不能据此单独把摩擦判错。',
'- 相对位移包括物体相对手腕的整体平移，不是纯接触面滑动；薄杯碰撞采用凸包近似，接触几何亦有局限。每个区域的峰值力可能聚合多指，不能当成单指损伤阈值。旧数据记录的掉落可能受到合成损伤判定掩盖。', '',
'## 3. 软体：杯子蛋糕 E 对比', '',
'实际蛋糕候选四面体表面、72.5 g、μ=0.88、假设 ν=0.35；E 分别取 42.5/85 kPa，在同一初始抓取姿态下各测试食指/中指目标 1/2/3 N（拇指为两倍）。两组均未满足现有完整抬升和接触条件。85 kPa 换另一姿态并将目标改为 2.5/3/3.5 N 后，最高目标的 1 次试验满足该条件（抬升约 '+nf(trial['lifted_mm'])+' mm）；仍属于单次诊断，两姿态力目标不完全相同。', '',
'该次成功的保持阶段平均三指接触力约 '+ ' / '.join(nf(f,2) for f in trial['hold_fn_N'])+' N，记录的三指单指峰值约 '+nf(trial_peak)+' N，超过当前蛋糕假设区间 2–10 N 的上端；但该诊断没有按统一时间定义运行损伤判定，也没有真实损伤实验，不能据此声称蛋糕实际损坏或安全。局部最大应变较大，需检查网格质量、接触及读数。', '',
'作为辅助，另用已有四面体做小变形线弹性静态计算：底面固定，顶部半径 15 mm 范围的节点压入 1 mm、ν=0.35，不含 XHand 和接触摩擦。同一蛋糕在 42.5/85 kPa 下的反力分别为 '+nf(vals[0],2)+'/'+nf(vals[1],2)+' N，符合该线性模型的比例关系；凯撒面包 100 kPa 为 '+nf(vals[2],2)+' N。不同外形和实际受约束节点数不同（蛋糕 14、面包 58），因此**不能将此差异当作二者真实手感差异或标定依据**。详细记录见 [静态计算](../outputs/risk_mvp/dataset48_parameter_pilot_v1/static_compression.json)。', '',
'## 4. 果冻：空心网格与质量', '',
'原视觉网格横截面呈单个外轮廓；当前候选 FEM 截面有明显内圈，实际是空心壳，体积约 '+nf(jelly['old_shell_volume_cm3'])+' cm³，不能直接代表实心果冻。已依外轮廓切片填充，生成独立实心近似网格，体积约 **'+nf(jelly['solid_volume_cm3'])+' cm³**；边界闭合，并通过 Genesis 构建（日志 `BUILD_OK`，约 45063 个四面体）。原始视觉网格并不闭合，新网格也是重建近似，不是实测内部结构。', '',
'如果采用该实心近似和先前的 1.009–1.043 g/cm³ 明胶密度假设，质量约为 **'+nf(jelly['solid_volume_cm3']*1.009)+'–'+nf(jelly['solid_volume_cm3']*1.043)+' g**；当前 68.5 g 对应约 '+nf(68.5/jelly['solid_volume_cm3'],3)+' g/cm³。质量未自动修改，实心网格未接入任何配置。[重建网格](../outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_solid_candidate/jelly_solid_candidate.obj) · [构建日志](../outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_solid_candidate/genesis_build.log)。', '',
'## 下一步', '',
'1. 在新的独立数据生成路径中保证摩擦在每次重置后生效，逐项确认手与物体接触系数；核实旧数据生成时的代码版本，再决定旧数据是否可用于摩擦参照。',
'2. 改善蛋糕抓取姿态与力跟踪，对变形、局部峰值应变和候选损伤力做同条件重复验证，再判断 85 kPa 是否需要调整。',
'3. 确定果冻按实心假设使用重建网格，联动修正质量与密度，并重新验证碰撞、体网格、变形和抓取。', '',
'## 可复现材料', '',
'- [刚体试验脚本](../scripts/verify_48_rigid_contact_pilot.py)、[软体试验脚本](../scripts/verify_48_soft_contact_pilot.py)、[静态按压脚本](../scripts/verify_48_static_compression.py)。',
'- [果冻截面检查脚本](../scripts/audit_48_jelly_sections.py)、[果冻实心候选脚本](../scripts/prepare_48_jelly_solid_candidate.py)。',
'- [第一组蛋糕试验](../outputs/risk_mvp/dataset48_parameter_pilot_v1/cupcake/summary.json)、[第二姿态试验](../outputs/risk_mvp/dataset48_parameter_pilot_v1/cupcake_pose2/summary.json)、[首次玻璃杯终端摘录](../outputs/risk_mvp/dataset48_parameter_pilot_v1/glass_cup_first_valid_console_copy.json)。', ''])
DOC.write_text('\n'.join(lines))
print(f'Wrote {DOC} and {OUT / "pilot_overview.png"}')
