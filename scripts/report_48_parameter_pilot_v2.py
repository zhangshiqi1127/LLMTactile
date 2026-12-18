#!/usr/bin/env python3
"""Make an inspectable report from completed isolated validation outputs."""
import json
import os
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'
REPORT = ROOT/'docs/dataset_48_parameter_pilot_v2.md'


def main():
    data = [json.loads(p.read_text()) for p in sorted((OUT/'replay').glob('*.json'))]
    data.sort(key=lambda d: d['name'])
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/risk_mvp_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Noto Sans CJK JP','Noto Sans CJK SC','WenQuanYi Zen Hei'):
        if name in names:
            plt.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']; break
    plt.rcParams['axes.unicode_minus'] = False
    if data:
        fig, ax = plt.subplots(figsize=(10, max(4,len(data)*.5+1.4)))
        for y, d in enumerate(data):
            old, new = d['rows'][0], d['rows'][-1]
            ax.plot([old['lifted_mm'],new['lifted_mm']], [y,y], color='#c3c9d0', lw=1.5,zorder=1)
            ax.scatter(old['lifted_mm'], y, s=65, marker='o', color='#3672ab', zorder=2)
            ax.scatter(new['lifted_mm'], y, s=75, marker='o' if new['held'] else 'x',
                       color='#e07935', linewidths=2, zorder=3)
        ax.axvline(30, color='#777', linestyle='--', lw=.8, label='抬升高度门槛 30 mm')
        ax.scatter([],[],c='#3672ab',label='旧质量 + 摩擦 0.8')
        ax.scatter([],[],c='#e07935',label='新质量 + 新摩擦：抓住')
        ax.scatter([],[],c='#e07935',marker='x',label='新质量 + 新摩擦：未抓住')
        ax.set_yticks(range(len(data)), [d['name'] for d in data]); ax.invert_yaxis()
        ax.set_xlabel('物体末端抬升高度（mm）'); ax.grid(axis='x',alpha=.2)
        ax.set_title('旧姿态下重新分配力：蓝点为旧质量对照，橙点为新参数')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2,fontsize=8); fig.tight_layout()
        fig.savefig(OUT/'legacy_replay_overview.png',dpi=150); plt.close(fig)
    lines = ['# 48 物体参数独立验证：第二轮', '', f"结果汇总时间：{datetime.now().astimezone():%Y-%m-%d %H:%M %z}。", '',
      '以已记录的成功示例为参照；全部为 Genesis 仿真诊断，未修改旧模型、旧参数或旧数据。旧样本保存了快照和控制输入，**不是逐帧关节轨迹**，下文是重运行而非精确轨迹回放。', '',
      '[重分配力对照图](../outputs/risk_mvp/dataset48_parameter_pilot_v2/legacy_replay_overview.png) · [固定旧目标力对照图](../outputs/risk_mvp/dataset48_parameter_pilot_v2/archived_force_overview.png) · [第一轮详细记录](dataset_48_parameter_pilot_v1.md) · [候选参数 v8](dataset_48_nominal_parameter_review_v8.md) · [手与物体摩擦映射](dataset_48_contact_friction_mapping_v1.md) · [复现方法](dataset_48_validation_reproduction.md)', '',
      '## 1. 摩擦重置保护与旧数据核查', '',
      '独立流程在每次恢复快照之后设置质量和摩擦。固定目标力和力度扫描使用更新后的保护器，读回物体及三指末端全部碰撞几何组合；玻璃杯两次重置实测均通过（μ 0.44 / 0.76，质量 155 / 175 g）。第 2 节的 11 个结果生成于保护器更新之前，只检查各接触部件的首个碰撞几何；李子随后使用完整保护器补跑。实现见 [参数保护](../scripts/dataset48_parameter_guard.py)、[实测记录](../outputs/risk_mvp/dataset48_parameter_pilot_v2/guard_live.json)。这仍会缩放整个机器人和物体摩擦，可能影响其他接触；未修改旧生产采集器。', '',
      '当前版本的对照中，重置使摩擦比例恢复到 1，而所设质量保留。[重置前后读回](../outputs/risk_mvp/dataset48_parameter_pilot_v2/guard_reset_probe.json)。frontend O 声明的源码提交 `a67dbf5` 中，`eval_seq.py` 也是先设置摩擦再调用试验；试验会恢复快照并重置场景。它与后续力轨迹对照共同支持旧随机摩擦可能未生效，但仍缺历史运行环境的完整记录，**不能证明所有历史数据的实际摩擦**。', '',
      '在历史摩擦得到进一步核实前，不应把旧记录里的 μ 当作实际接触系数标签，也不应仅凭这些记录声称完成了跨摩擦系数泛化验证。新流程须保存重置后的实际读回值；旧数据、模型和正在进行的测试不改。', '',
      '## 2. 旧成功示例对照', '',
      '每物体选旧记录中质量最接近新候选的成功 equal 策略样本，采用同一旧快照、策略、力缩放和默认分配器。每行 4 种设置均重新运行；表中的“抓住”只代表抬升和末端三指接触判定，未纳入损伤。相同姿态各一次，不能作为成功率。', '',
      '| 物体 | 旧/新质量 g | 旧记录 μ / 新 μ | 旧质量 + μ0.8 | 旧质量 + 记录 μ | 新质量 + μ0.8 | 新质量 + 新 μ | 新条件峰值区域力 N |',
      '|---|---:|---:|---|---|---|---|---:|']
    for d in data:
        r = d['rows']; old=d['historical_record']
        def held(x): return ('抓住' if x['held'] else '未抓住')+f" ({x['lifted_mm']:.1f} mm)"
        lines.append(f"| {d['name']} | {1000*old['mass_kg']:.1f} / {r[-1]['mass_g']:.1f} | {old['mu']:.2f} / {r[-1]['mu']:.2f} | "+' | '.join(held(x) for x in r)+f" | {r[-1]['region_force_max_N']:.1f} |")
    lines += ['', '注意：一次性更换质量、摩擦后旧控制器可能不再适用；未抓住并不自动说明新参数有误，旧成功也不保证新条件仍成功。不同区域力可累计多指；单次结果也受接触几何、控制器、计算扰动影响。若“旧 μ”本来没有实际生效，第二列只是反事实试验。', '',
              '早期采集批次中草莓 300 条记录没有抬升超过 30 mm 的样本；后续 frontend O 使用另一抓取快照，存在成功记录。肉桂卷该批 144 条中有 14 条满足抓住判定，但没有同时满足未触发虚拟损伤的样本。以上仅限各自所审计的数据；四个面包使用另一套 FEM 流程。', '']
    strawberry=OUT/'strawberry_frontend/comparison.json'
    if strawberry.exists():
        s=json.loads(strawberry.read_text());x,y=s['rows'][0],s['rows'][-1]
        flags=' / '.join('触发' if y[k]['broke'] else '未触发' for k in ('v8_low','v8_mid','v8_high'))
        lines += [f"草莓后续成功示例：使用 frontend N 的快照、重建的 seed=100 首个实例和 equal 控制器，旧质量约 {x['mass_g']:.2f} g、μ=0.8 时{'抓住' if x['held'] else '未抓住'}；新质量 {y['mass_g']:.1f} g、μ={y['mu']:.2f} 时{'抓住' if y['held'] else '未抓住'}，低 / 中 / 高三个候选阈值的虚拟损伤依次为 {flags}。新条件的分配器可行比例为 {y['alloc_ok_frac']:.1%}，因此不能把这一次抓住当成可靠的力分配验证。frontend O 记录给出的来源提交为 `a67dbf5`，与当前采样、场景和控制等六个核心文件无差异；原始记录没有保存质量、摩擦及目标力轨迹，旧实例从默认参数和随机种子重建，不能证明历史运行配置完全一致。[草莓详细对照](../outputs/risk_mvp/dataset48_parameter_pilot_v2/strawberry_frontend/comparison.json)。",'']
    jelly=OUT/'jelly_solid/summary.json'
    if jelly.exists():
        x=json.loads(jelly.read_text()); envs=x['runs'][0]['envs']
        lines += ['## 3. 果冻', '',
          f"实心近似网格约 212.3 cm³；假设密度约 1.027 g/cm³，测试质量 **218 g**，E=35 kPa、μ=0.35、ν=0.35。单一姿态下目标力 "+' / '.join(f"{e['force_N']:g}" for e in envs)+' N，三次均未满足抓住判定。该质量与网格体积自洽，但非实测，旧 68.5 g 未修改。',
          '2026-12-10 用户决定保留当前约 85 × 85 × 53 mm 的外形。独立验证继续使用与实心体积、假设密度相容的约 218 g 候选；这不是实测值，也未替换 v8 的 68.5 g 历史草案或接入旧流程。',
          f"最大压缩应变读数分别为 "+' / '.join(f"{e['strain_peak']:.4f}" for e in envs)+'，接近计算截断上限，需要结合单元体积与接触诊断；不能凭该数认定真实材料破裂。',
          '[果冻试验](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_solid/summary.json) · [外形与截面](../outputs/risk_mvp/dataset48_parameter_pilot_v1/jelly_sections.png)', '']
    inv=OUT/'jelly_inversion/tet_volume_ratio_audit.json'
    if inv.exists():
        z=json.loads(inv.read_text());rs=z['rows'];
        if rs:
            lines += [f"第二姿态单元检查每 5 个控制周期抽样：观测到最多 {max(r['inverted'] for r in rs)} 个单元相对参考状态翻转，最小体积比 {min(r['min_volume_ratio'] for r in rs):.4g}；详情 [单元审计](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_inversion/tet_volume_ratio_audit.json)。抽样不能排除间隙中的异常；该诊断不代表真实果冻破裂。",'']
    smooth_geo=OUT/'jelly_smooth_candidate_v3/geometry.json'
    if smooth_geo.exists():
        g=json.loads(smooth_geo.read_text())
        lines += [f"已生成独立平滑旋转体试验网格，包围尺寸与重建候选一致，体积 {g['volume_cm3']:.1f} cm³，质量 218 g 对应密度 {g['mass_218g_implied_density_kg_m3']:.1f} kg/m³。它改变了局部外形，仅用于数值对照，不自动替换资产。[外形截面对照](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_sections.png)。",'']
    smooth_audit=OUT/'jelly_smooth_inversion/tet_volume_ratio_audit.json'
    if smooth_audit.exists():
        q=json.loads(smooth_audit.read_text());rr=q['rows']
        if rr:
            lines += [f"平滑候选按相同方式抽样，最多 {max(r['inverted'] for r in rr)} 个单元相对参考状态翻转、最小体积比 {min(r['min_volume_ratio'] for r in rr):.4g}；结果见 [平滑单元审计](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_inversion/tet_volume_ratio_audit.json)。仅作相同设置下的数值比较。",'']
    finer=OUT/'jelly_smooth_dt600/tet_volume_ratio_audit.json'
    if finer.exists():
        q=json.loads(finer.read_text());rr=q['rows']
        if rr:
            lines += [f"平滑候选将物理步长从 1/300 秒缩小到 1/600 秒后，同样每 5 个控制周期抽样，最多 {max(r['inverted'] for r in rr)} 个单元翻转，最小体积比 {min(r['min_volume_ratio'] for r in rr):.4g}。[数值稳定性图](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_stability.png)。它仍是抽样诊断，不能排除未采样瞬间的问题。",'']
    gentle=OUT/'jelly_smooth_gentle/tet_volume_ratio_audit.json'
    gentle_summary=OUT/'jelly_smooth_gentle/summary.json'
    if gentle.exists() and gentle_summary.exists():
        rr=json.loads(gentle.read_text())['rows'];ee=json.loads(gentle_summary.read_text())['runs'][0]['envs']
        if rr:
            bad=[c for v in rr for c in v.get('inverted_sample_normalized_centers',[])]
            loc=''
            if bad:
                z=[c[2] for c in bad];height=f'{min(z):.2f}' if round(min(z),2)==round(max(z),2) else f'{min(z):.2f}–{max(z):.2f}'
                loc=f"被采样到的翻转单元中心相对高度约为 {height}（底部 0、顶部 1）。"
            lines += [f"低速接触（降低闭合速度和压入力控制增益、延长闭合上限）下，抽样最多 {max(r['inverted'] for r in rr)} 个单元翻转，三个力目标中 {sum(e['success'] for e in ee)} 个抓住。"+loc+
              '该试验更改了控制时序，不能与原试验作单因素归因；未采样瞬间仍可能出现异常。[低速审计](../outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_gentle/tet_volume_ratio_audit.json)。','']
    neo=OUT/'neohookean_implicit_repro.log'
    if neo.exists() and 'Gradient computation is not implemented for stable_neohookean model' in neo.read_text(errors='replace'):
        lines += ['试图换用稳定 Neo-Hookean 材料时，当前 Genesis 的隐式 FEM 最小球体示例在求解时因梯度未实现而失败，因此它不能直接替代当前材料设置；这不排除使用其他求解方式或补全实现。[复现实例](../scripts/check_48_neohookean_implicit.py) · [日志](../outputs/risk_mvp/dataset48_parameter_pilot_v2/neohookean_implicit_repro.log)。','']
    neox=OUT/'neohookean_explicit_probe.log'
    if neox.exists() and 'EXPLICIT_SMOKE_OK' in neox.read_text(errors='replace'):
        lines += ['同一材料的显式 FEM 最小球体完成了 10 × 0.2 ms 无手接触步进，位置有限；这只是构建冒烟检查，并未验证长时间稳定性、手指接触或真实果冻材料。[脚本](../scripts/check_48_neohookean_explicit.py) · [日志](../outputs/risk_mvp/dataset48_parameter_pilot_v2/neohookean_explicit_probe.log)。','']
    soft=OUT/'soft_damage_trace_audit.json'
    if soft.exists():
        sd=json.loads(soft.read_text()); cup=next((r for r in sd if r['object']=='new_27'),None)
        lines += ['## 4. 软体接触力与损伤区间', '']
        if cup:
            e=next((e for e in cup['envs'] if e['held']),None)
            if e:
                lines += [f"蛋糕 E=85 kPa 的一次抓住试验，以每指代表单个区域、连续 3 个 60 Hz 控制样本作为代理时，最大持续力约 {max(e['max_sustained_N']):.2f} N；候选区间为 2–10 N，{'超过' if e['high']['crossed'] else '未超过'}上限。该力是仿真估计，代理区域及时间采样并不等于真实损伤实验，不能直接认定真实损坏。",'']
        fixed=OUT/'cupcake_fixed_hand/summary.json'
        if fixed.exists():
            old=json.loads((ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v1/cupcake_pose2/summary.json').read_text())['runs'][0]['envs']
            new=json.loads(fixed.read_text())['runs'][0]['envs']
            f=lambda es:' / '.join('抓住' if x['success'] else '未抓住' for x in es)
            mapped=next((v for v in sd if v['source']==str((OUT/'cupcake_fixed_hand').relative_to(ROOT))),None)
            extra=''
            if mapped:
                ok=next((v for v in mapped['envs'] if v['held']),None)
                if ok:extra=f"固定手部设置中，抓住那组的最大持续力代理为 {max(ok['max_sustained_N']):.2f} N，{'触发' if ok['high']['crossed'] else '未触发'}候选上限对应的虚拟判定。"
            lines += ['相同蛋糕姿态及三个目标力下，手部 / FEM 摩擦设为 0.88 / 0.88 的结果为 '+f(old)+'；改为 0.8 / 0.968 后的结果为 '+f(new)+'。两组指腹—FEM 有效摩擦均为 0.88，但物体的地面摩擦可能改变；不能将结果差异直接解释为指腹接触摩擦差异。'+extra,'']
        lines += ['[软体力轨迹审计](../outputs/risk_mvp/dataset48_parameter_pilot_v2/soft_damage_trace_audit.json)。候选区间的上、下界代表不同假设阈值，不应将越界本身视为所有实例必然损坏。本轮软体采用均匀弹性模型；阈值触发是额外的虚拟判定，不会模拟真实撕裂或不可恢复损伤。','']
    bread=OUT/'kaiser_legacy_replay/comparison.json'
    if bread.exists():
        b=json.loads(bread.read_text()); lines += ['## 5. 旧面包成功条件重运行', '', '凯撒面包单环境对照：','']
        for case in b['cases']:
            r=case['result']['envs'][0]
            lines.append(f"- {case['case']}：{'抓住' if r['success'] else '未抓住'}，抬升 {r['lifted_mm']:.1f} mm，峰值应变 {r['strain_peak']:.3f}。")
        lines += ['','两组使用旧外形和同一旧控制设置；新组替换质量、E 和摩擦，泊松比沿用旧值，未验证新网格。旧偏移经原随机种子恢复，但批量环境数量不同；不能称为逐帧回放。旧软体记录的 safe_success 按抓住且未触发虚拟力阈值计算，单独记录的 broke_strain 没有并入该标签。[详细条件](../outputs/risk_mvp/dataset48_parameter_pilot_v2/kaiser_legacy_replay/comparison.json)','']
        lines += ['只读核查旧 `soft_collect_b1`：编织面包的 14 条 safe_success 中有 3 条同时标记 broke_strain；凯撒面包为 80 条中 1 条。应变阈值本身也是仿真假设，这表明标签定义不同，不足以判定这些实物真的损坏。','']
        lines += ['同一旧文件 576 行中有 223 行使用未加引号的 `Infinity` 表示损伤阈值没有观测到上界；这不是标准 JSON 数值。旧文件未改动，新诊断的复制记录用字符串 `"+Infinity"` 保留删失含义。后续转换时应显式保留“未观测到上界”的标记，而不是把它当成真实阈值。','']
    for path in sorted((OUT/'bread_replays').glob('*/comparison.json')):
        b=json.loads(path.read_text());cases=b['cases'];ref=cases[0]['result']['envs'][0]
        breadname={'bread_braid':'编织面包','bread_sesame_ring':'芝麻面包圈','bread_cinnamon_roll':'肉桂卷'}.get(b['object'],b['object'])
        extra=''
        trace_audit=OUT/'soft_damage_trace_audit.json'
        if trace_audit.exists():
            src=str((path.parent/'v8_parameters_candidate_mesh').relative_to(ROOT))
            ar=next((v for v in json.loads(trace_audit.read_text()) if v['source']==src),None)
            if ar:
                trial=ar['envs'][0]
                extra='；新候选网格低 / 中 / 高阈值代理：'+' / '.join('触发' if trial[k]['crossed'] else '未触发' for k in ('low','midpoint','high'))
        lines += [f"{breadname}单环境试验：旧条件{'抓住' if ref['success'] else '未抓住'}；"+
          '；'.join(f"{c['case']} {'抓住' if c['result']['envs'][0]['success'] else '未抓住'}" for c in cases[1:])+extra+'。'+
          ('旧条件未复现，不能据此将差异归因于新参数。' if not ref['success'] else '')+
          ('原样本触发过旧虚拟力阈值，属于抓住但不满足旧安全标签。' if not b['old_record']['safe_success'] else ''), '']
    for path in sorted((OUT/'bread_batch_replays').glob('*/comparison.json')):
        b=json.loads(path.read_text());idx=b['historical_record']['env']
        breadname={'bread_braid':'编织面包','bread_sesame_ring':'芝麻面包圈','bread_cinnamon_roll':'肉桂卷'}.get(b['object'],b['object'])
        cs=b['cases'];extra=''
        trace_audit=OUT/'soft_damage_trace_audit.json'
        if trace_audit.exists():
            src=str((path.parent/'v8_parameters_old_mesh').relative_to(ROOT))
            ar=next((v for v in json.loads(trace_audit.read_text()) if v['source']==src),None)
            if ar:
                trial=next(v for v in ar['envs'] if v['env']==idx)
                extra='；新条件低 / 中 / 高阈值代理：'+' / '.join('触发' if trial[k]['crossed'] else '未触发' for k in ('low','midpoint','high'))
        original_label='原安全成功' if b['historical_record']['safe_success'] else '原抓住但触发虚拟损伤'
        lines += [f"{breadname}原始 12 环境整批重运行，选中{original_label}环境 {idx}："+
          '；'.join(f"{c['case']} {'抓住' if c['result']['envs'][idx]['success'] else '未抓住'}" for c in cs)+extra+
          ('。旧条件未复现，不能将新旧差异归因于新参数' if not cs[0]['result']['envs'][idx]['success'] else '')+
          f"。[完整结果](../{path.relative_to(ROOT)})",'']
    repro=OUT/'soft_reproduction_audit.json'
    if repro.exists():
        audit=json.loads(repro.read_text())['objects']
        sm=next((x for x in audit if x['object']=='bread_sesame_ring'),None)
        if sm:
            t=sm.get('first_time_over_0p1N_s')
            diff=f'指力轨迹约在 {t:.2f} 秒起出现超过 0.1 N 的差异' if t is not None else '未检测到可比较的超过 0.1 N 的指力差异'
            lines += [f"芝麻面包圈旧条件重跑与存档的表面网格字节{'一致' if sm['mesh_byte_identical'] else '不同'}、12 个偏移{'一致' if sm['offsets_exact_equal'] else '不同'}、阶段序列{'一致' if sm['phase_sequence_exact_equal'] else '不同'}，四面体数分别为 {sm['old_tet_count']} / {sm['rerun_tet_count']}；{diff}。数量一致仍不能证明历史求解器状态和具体四面体连接相同。[复现输入核查](../outputs/risk_mvp/dataset48_parameter_pilot_v2/soft_reproduction_audit.json)。",'']
        alt=next((x for x in audit if x.get('case')=='bread_sesame_ring_inst0003_env2'),None)
        if alt:
            lines += [f"另一个历史成功样本（instance {alt['instance']}、环境 {alt['env']}）旧条件重跑{'抓住' if alt['rerun_held'] else '未抓住'}；表面网格、偏移和阶段序列{'均相同' if alt['mesh_byte_identical'] and alt['offsets_exact_equal'] and alt['phase_sequence_exact_equal'] else '并非全部相同'}。仍不能把这种历史复现差异归因于新参数。",'']
        cinnamon=next((x for x in audit if x['object']=='bread_cinnamon_roll'),None)
        if cinnamon:
            lines += [f"肉桂卷原记录为抓住但触发旧虚拟损伤；整批旧条件重跑{'抓住' if cinnamon['rerun_held'] else '未抓住'}，表面网格、偏移和阶段序列{'均相同' if cinnamon['mesh_byte_identical'] and cinnamon['offsets_exact_equal'] and cinnamon['phase_sequence_exact_equal'] else '并非全部相同'}。",'']
    factors=OUT/'kaiser_factors/comparison.json'
    if factors.exists():
        b=json.loads(factors.read_text());lines += ['凯撒面包单因素复测：'+
          '；'.join(f"{c['case']} {'抓住' if c['result']['envs'][0]['success'] else '未抓住'}" for c in b['cases'])+
          '。每个条件一次，不能确定单一因果。[详细记录](../outputs/risk_mvp/dataset48_parameter_pilot_v2/kaiser_factors/comparison.json)','']
    archived=[json.loads(p.read_text()) for p in sorted((OUT/'archived_force').glob('*.json'))]
    if archived:
        archived.sort(key=lambda d:d['name'])
        fig, ax = plt.subplots(figsize=(10, max(4,len(archived)*.5+1.6)))
        for y,d in enumerate(archived):
            old,new=d['rows'][0],d['rows'][-1]
            ax.plot([old['lifted_mm'],new['lifted_mm']],[y,y],color='#c3c9d0',lw=1.5,zorder=1)
            ax.scatter(old['lifted_mm'],y,s=65,marker='o',color='#3672ab',zorder=2)
            ax.scatter(new['lifted_mm'],y,s=75,marker='o' if new['held'] else 'x',color='#e07935',linewidths=2,zorder=3)
        ax.axvline(30,color='#777',linestyle='--',lw=.8,label='抬升高度门槛 30 mm')
        ax.scatter([],[],c='#3672ab',label='旧质量 + 摩擦 0.8')
        ax.scatter([],[],c='#e07935',label='新质量 + 新摩擦：抓住')
        ax.scatter([],[],c='#e07935',marker='x',label='新质量 + 新摩擦：未抓住')
        ax.set_yticks(range(len(archived)),[d['name'] for d in archived]);ax.invert_yaxis()
        ax.set_xlabel('物体末端抬升高度（mm）');ax.grid(axis='x',alpha=.2)
        ax.set_title('固定旧目标力重运行：旧质量对照与新质量、新摩擦')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2,fontsize=8)
        fig.tight_layout();fig.savefig(OUT/'archived_force_overview.png',dpi=150);plt.close(fig)
        lines += ['## 6. 固定旧目标力重运行', '',
          '与第 2 节不同，本节保持旧成功样本记录的三指目标力序列，并使用同一抬升程序；旧记录为 float16、30 Hz，插值至 60 Hz。手指位置是闭环生成的，旧关节轨迹没有保存，因此仍非逐帧轨迹回放。每物体仅一个样本。', '',
          '| 物体 | 旧条件 μ0.8 | 新质量与新摩擦 | 新条件低 / 中 / 高阈值虚拟损伤 |', '|---|---|---|---|']
        for d in sorted(archived,key=lambda x:x['name']):
            old,new=d['rows'][0],d['rows'][-1]
            def fmtrow(x): return ('抓住' if x['held'] else '未抓住')+f" ({x['lifted_mm']:.1f} mm)"
            flags=' / '.join('触发' if new[k]['broke'] else '未触发' for k in ('v8_low','v8_mid','v8_high'))
            lines.append(f"| {d['name']} | {fmtrow(old)} | {fmtrow(new)} | {flags} |")
        lines += ['', '[目标力重运行脚本](../scripts/verify_48_archived_force_replay.py)；归档目标力的低采样率和数值精度可能改变接触结果。', '']
        match=OUT/'legacy_trace_match.json'
        if match.exists():
            mm=json.loads(match.read_text())['objects']
            if len(mm)==len(archived):
                wins=sum(r['matches'][0]['rmse_N'] < r['matches'][1]['rmse_N'] for r in mm)
                lines += [f"将同一目标力下三指力的 30 Hz 重运行轨迹与旧档案比较：{len(mm)} 个样本中有 {wins} 个的 μ=0.8 轨迹均方根误差更低。不同对象各选一个旧成功样本，不能据此推断所有旧样本的真实摩擦。[误差明细](../outputs/risk_mvp/dataset48_parameter_pilot_v2/legacy_trace_match.json)。",'']
    sweeps=[json.loads(p.read_text()) for p in sorted((OUT/'force_sweep').glob('*.json'))]
    if sweeps:
        lines += ['## 7. 新参数下的抓取力扫描', '',
          '每个物体保持新质量、新摩擦和旧抓取姿态，扫描旧样本力度倍率的 0.75–2 倍。此处分配器的摩擦估计为 min(0.5, 0.8×新摩擦)，可能不同于上节；因此只能在本表各倍率间比较。损伤是区域力的虚拟判定，不代表实测。', '',
          '| 物体 | 抓住的相对力度倍率 | 其中低 / 中 / 高阈值均未触发的倍率 |', '|---|---|---|']
        for s in sweeps:
            held=[x for x in s['rows'] if x['held']]
            safe=[x for x in held if not x['low']['broke'] and not x['mid']['broke'] and not x['high']['broke']]
            fmt=lambda xs: '、'.join(f"{x['scale_relative_to_archived']:g}" for x in xs) or '无'
            lines.append(f"| {s['name']} | {fmt(held)} | {fmt(safe)} |")
        lines += ['', '单次扫描不能证明存在或不存在可行抓取；提升力度也可能增加虚拟损伤，甚至因接触变化再次掉落。力度倍率作用在分配器之后，目标可能超过其 8 N 上限，尚未验证真机能力。低 / 中 / 高分别指候选区间的三个固定阈值，不是三个真实损伤观测。', '']
    scopes=[json.loads(p.read_text()) for p in sorted((OUT/'contact_scope').glob('*.json'))]
    if scopes:
        lines += ['## 8. 摩擦设置范围对照', '',
          '保持物体和三指末端摩擦相同，比较“整台机器人各部位一起设置”与“只设置三指末端，其余机器人部位保留基准摩擦”。每组同一姿态下有两个重复环境；下表报告首组结果和所有重复中的接触峰值。', '',
          '| 物体 | 整台机器人 | 仅三指末端 | 其他机器人部位与物体接触力峰值 N | 机器人与桌面接触力峰值 N |', '|---|---|---|---:|---:|']
        for s in scopes:
            first,second=s['rows'][0:2];v=max(x['max_other_robot_object_N'] for x in s['rows']);t=max(x['max_robot_table_N'] for x in s['rows'])
            fmt=lambda x:('抓住' if x['held'] else '未抓住')+f" ({x['lifted_mm']:.1f} mm)"
            lines.append(f"| {s['name']} | {fmt(first)} | {fmt(second)} | {v:.2f} | {t:.2f} |")
        lines += ['', '其余机器人部位仍可能接触物体，且这类接触在“仅三指末端”设置下使用基准摩擦。以上是单个姿态的诊断，不保证所有姿态都无差异。[对照脚本](../scripts/verify_48_contact_scope.py)。','']
    lines += ['## 当前结论与后续', '',
      '1. 48 个候选仍是独立草案，尚未完成校准；旧模型及采集流程没有切换。12 个柔软类有 FEM 模量候选，另外 13 个刚体条目的 E 只是描述性记录，刚体仿真中不会产生对应的形变。',
      '2. 先查清果冻单元异常和旧摩擦生效情况，再分离姿态、质量、摩擦及力控制对结果的影响。果冻轨迹虽没有非有限数值，仍观测到单元翻转；不能仅以没有 NaN 作为稳定性依据。不能为了让旧姿态成功而直接更改已讨论的摩擦。',
      '3. 将剩余物体和不同姿态、扰动补齐；损伤区间需要明确判定时间、接触区域和现实标定，不能仅靠模拟验证真实性。', '',
      '脚本：[刚体重运行](../scripts/verify_48_legacy_replay.py)、[软体重运行](../scripts/verify_48_soft_legacy_replay.py)、[软体损伤审计](../scripts/audit_48_soft_damage_traces.py)、[单元诊断](../scripts/verify_48_soft_inversion.py)。']
    if (OUT/'provenance_posthoc.json').exists():
        lines += ['', '[本次汇总时的软件和输入哈希](../outputs/risk_mvp/dataset48_parameter_pilot_v2/provenance_posthoc.json)仅记录当前状态，不能替代历史运行环境记录。']
    REPORT.write_text('\n'.join(lines)+'\n')
    print('wrote',REPORT,'with',len(data),'rigid objects')


if __name__ == '__main__': main()
