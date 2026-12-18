#!/usr/bin/env python3
"""Summarize isolated pose/force scans with conservative force bounds."""
import json
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1'
DOC = ROOT/'docs/dataset_48_parameter_search_v1.md'
PARAMS = json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']
BY_ID = {o['id']:o for o in PARAMS}


def bounds(fn, phase):
    fn = np.asarray(fn, float)[np.asarray(phase) != 'settle']
    if len(fn)<3 or not np.isfinite(fn).all() or fn.min() < -1e-7:
        raise ValueError('invalid force data')
    finger = np.minimum(np.minimum(fn[:-2],fn[1:-1]),fn[2:]).max(axis=(0,2))
    total=fn.sum(axis=2)
    upper=np.minimum(np.minimum(total[:-2],total[1:-1]),total[2:]).max(axis=0)
    return finger,upper


def classify(low, high, threshold):
    return '触发' if low>threshold else '未触发（保守界）' if high<=threshold else '不确定'


def main():
    result=[]
    source_paths={}
    rigid_folders=list(('glass_cup','glass_cup_refine','tomato_can','tomato_can_alt','tomato_can_alt2','tomato_can_mu08_control','plum','apple','apple_refine','tomato_fruit','tuna_can','ice_cream_cone_multiconvex','paper_tube_multiconvex'))
    rigid_folders += sorted(p.name for p in OUT.glob('expand_new_*') if p.is_dir())
    rigid_folders += sorted(p.name for p in OUT.glob('nonconvex_expand_new_*') if p.is_dir())
    for folder in rigid_folders:
        p=OUT/folder/'summary.json'
        if not p.exists(): continue
        source_paths[folder]=p.relative_to(ROOT)
        d=json.loads(p.read_text()); oid=d['object']; lo,hi=d['damage_interval_N']
        for force in sorted(set(r['target_index_middle_N'] for r in d['rows'])):
            z=np.load(OUT/folder/f'trace_{force:g}.npz')
            lb,ub=bounds(z['fn'],z['phase'])
            rows=[r for r in d['rows'] if r['target_index_middle_N']==force]
            for row in rows:
                i=row['env']
                result.append(dict(object=oid,name=d['name'],kind='刚体邻近姿态',source=folder,
                    env=i,mu=d['mu'],mu_source=d.get('mu_source','v8 candidate'),offset_mm=(np.asarray(row['offset_m'])*1000).tolist(),target_N=force,
                    thumb_target_N=2*force,held=row['success'],lower_N=float(lb[i]),upper_N=float(ub[i]),
                    lift_mm=1000*row['lift_m'], thresholds_N=[lo,(lo+hi)/2,hi],
                    threshold_results=[classify(lb[i],ub[i],t) for t in [lo,(lo+hi)/2,hi]],
                    drift_mm=row['drift_mm'],rot_deg=row['rot_deg'],pre_touch=row['pre_touch'],
                    all_hold_contact=all(x>.95 for x in row['hold_contact_frac'].values())))
    soft_sources=[('cupcake_previous_fixed_hand','new_27',ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/cupcake_fixed_hand'),
                  ('cupcake_gentle','new_27',OUT/'cupcake_gentle'),
                  ('cupcake_alt','new_27',OUT/'cupcake_alt'),
                  ('cupcake_grid','new_27',OUT/'cupcake_grid'),
                  ('bread_previous_old_mesh','bread_braid',ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/bread_batch_replays/bread_braid/v8_parameters_old_mesh'),
                  ('bread_braid_gentle','bread_braid',OUT/'bread_braid_gentle'),
                  ('sponge_soft_v2','new_25',OUT/'sponge_soft_v2'),
                  ('tofu_soft','new_31',OUT/'tofu_soft'),
                  ('jelly_gentle_baseline','new_30',ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2/jelly_smooth_gentle'),
                  ('jelly_gentle_beta003','new_30',OUT/'jelly_gentle_beta003'),
                  ('jelly_smooth32_gentle','new_30',OUT/'jelly_smooth32_gentle'),
                  ('jelly_smooth32_60hz','new_30',OUT/'jelly_smooth32_60hz')]
    soft_sources += [(p.name,p.name.removeprefix('soft_expand_').split('_retry')[0],p) for p in sorted(OUT.glob('soft_expand_new_*')) if p.is_dir()]
    for folder,oid,base in soft_sources:
        p=base/'summary.json'
        if not p.exists(): continue
        source_paths[folder]=p.relative_to(ROOT)
        d=json.loads(p.read_text()); obj=BY_ID[oid]; lo,hi=obj['damage']['scenario_force_N']
        if not d.get('runs') or 'envs' not in d['runs'][0]:continue
        run=d['runs'][0]; z=np.load(next(base.glob('grasp_E*.npz')))
        lb,ub=bounds(z['fn_imp'],z['phase'])
        inv=base/'tet_volume_ratio_audit.json'
        invdata=json.loads(inv.read_text()) if inv.exists() else {'rows':[]}
        for row in run['envs']:
            i=row['env']; ir=[x for x in invdata['rows'] if x['reference']==f'settled_env{i}']
            result.append(dict(object=oid,name=obj['name'],kind='软体固定姿态',source=folder,
                env=i,offset_mm=row['offset_mm'],target_N=row['force_N'],thumb_target_N=2*row['force_N'],
                held=row['success'],lower_N=float(lb[i]),upper_N=float(ub[i]),lift_mm=row['lifted_mm'],
                thresholds_N=[lo,(lo+hi)/2,hi],threshold_results=[classify(lb[i],ub[i],t) for t in [lo,(lo+hi)/2,hi]],
                inversion_sampling=invdata.get('sampling'),max_inverted_sampled=max((x['inverted'] for x in ir),default=None),
                min_volume_ratio_sampled=min((x['min_volume_ratio'] for x in ir),default=None),
                pre_touch=row['pre_touch']))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines=['# 新参数下抓取姿态与力度搜索','',f'汇总时间：{datetime.now().astimezone():%Y-%m-%d %H:%M %z}。','',
           '独立仿真，未接入训练。刚体每个目标力测试选定中心邻近 9 个位置；软体按各组设定测试固定位置或位置网格。新增刚体按来源使用单凸包或强制多凸分解；接触真实性均尚未验证。',
           '“抓住”是仿真接触和抬升判据；刚体搜索还要求保持阶段位移和旋转较小，软体使用另一套判据，两者不可直接比较。阈值是经验设定的虚拟损伤，不是实物破坏测试。',
           '力度列为食指和中指目标力，拇指目标为两倍；目标力不是实际接触力。','',
           '损伤判定使用连续 3 个 60 Hz 样本，排除 settle。假设每根手指的合力落在一个区域，单指最大持续力是区域持续力的下界，'
           '三指合力的最大持续值是上界；低于阈值的上界意味着该代理保守地未触发，'
           '下界高于阈值意味着已触发，二者之间为不确定。仅覆盖三指力且是离散采样，'
           '手指同时覆盖多个区域时下界不成立；也不保证其他机器人部位接触、亚采样峰值或真实材料安全。','',
           '| 物体 | 搜索组 | 力度 N | 样例数 | 抓住 | 低阈值保守未触发 | 低阈值不确定 | 中阈值保守未触发 | 高阈值保守未触发 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    groups=[]
    for r in result:
        key=(r['object'],r['name'],r['source'],r['target_N'])
        if key not in groups:groups.append(key)
    for oid,name,source,force in groups:
        rr=[r for r in result if (r['object'],r['source'],r['target_N'])==(oid,source,force)]
        held=[r for r in rr if r['held']]
        count=lambda i,word:sum(r['threshold_results'][i]==word for r in held)
        lines.append(f"| {name} | [{source}](../{source_paths[source]}) | {force:g} | {len(rr)} | {len(held)} | {count(0,'未触发（保守界）')} | {count(0,'不确定')} | {count(1,'未触发（保守界）')} | {count(2,'未触发（保守界）')} |")
    lines += ['', '低阈值下，抓住数减去“保守未触发”和“不确定”才是触发数；中、高阈值未计入保守未触发的样例可能触发，也可能不确定。各组包含不同设置或重复运行，所有计数只针对有限搜索，不是独立样本意义上的泛化成功率。',
              '逐样例位置、实际力上下界和单元翻转抽样见 [机器可读结果](../outputs/risk_mvp/dataset48_parameter_search_v1/analysis.json)。',
              '', '## 刚体未通过判据的排查', '',
              '以下“抬起且保持三指接触”尚未检查相对手部位移和旋转，不能直接当作稳定抓取；接近时就触碰表示闭合前已有接触。', '',
              '| 物体 | 搜索组 | 样例 | 闭合前已接触 | 抬起且保持三指接触 | 通过完整判据 |',
              '|---|---|---:|---:|---:|---:|']
    for source in source_paths:
        rr=[r for r in result if r['source']==source and r['kind']=='刚体邻近姿态']
        if not rr:continue
        lifted=sum(r['lift_mm']>35 and r['all_hold_contact'] for r in rr)
        lines.append(f"| {rr[0]['name']} | [{source}](../{source_paths[source]}) | {len(rr)} | {sum(r['pre_touch'] for r in rr)} | {lifted} | {sum(r['held'] for r in rr)} |")
    cakes=[r for r in result if r['source']=='cupcake_grid' and r['held']]
    if cakes:
        r=max(cakes,key=lambda x:x['lower_N'])
        lines += ['', f"蛋糕网格试验的抓住样例中，环境 {r['env']} 的单指连续三次采样力代理达到 {r['lower_N']:.2f} N；食指目标力为 {r['target_N']:g} N。这是仿真的冲量估计，可能与接触数值和控制有关，未证明真机能产生同样的力或真实蛋糕损坏；应优先检查力读数与控制。"]
    lines += [
              '', '## 果冻单元稳定性', '',
              '在确认尺寸和 218 g 候选下，对比原平滑网格、提高阻尼、减少网格表面细分；均为数值诊断，未替换原资产。默认每 5 个控制周期抽样；`jelly_smooth32_60hz` 是独立重运行，每个控制周期抽样。它和低频采样并非对同一条轨迹的重分析，差异可能来自运行间变化，不可归因于抽样频率。均未检查每个物理子步，因此未看到翻转不保证其间没有翻转。', '',
              '| 对照 | 食指目标力 N | 抓住 | 抽样最多翻转单元 | 抽样最小体积比 |',
              '|---|---:|---|---:|---:|']
    for r in result:
        if r['object']!='new_30':continue
        v=r['min_volume_ratio_sampled']
        lines.append(f"| `{r['source']}` | {r['target_N']:g} | {'是' if r['held'] else '否'} | {r['max_inverted_sampled'] if v is not None else '待生成'} | {f'{v:.4f}' if v is not None else '待生成'} |")
    lines += ['',
              '罐头和玻璃等刚体姿态搜索采用邻近单一朝向，手指力目标未必等于执行器真实能力。`tomato_can_mu08_control` 是摩擦 0.8 的反事实对照，其余使用 v8 摩擦候选；对照没有更改候选参数。`bread_previous_old_mesh` 使用旧面包网格，其 FEM / 手摩擦为 0.88 / 0.88；新候选网格的对照使用 0.968 / 0.8，指腹有效摩擦相同但地面摩擦可能不同。',
              '', '新增的 24 个非软体中，14 个有单凸包候选；另 10 个已有非凸表面候选，不能等同于资产缺失。非凸资产使用强制多凸分解时仍需逐项确认碰撞几何；餐盒和金属文具盒含多个源碰撞部件，暂未作为单刚体自动合并。任何刚体碰撞模型都不能验证薄壁的压瘪或破裂。[逐物体资产检查](../outputs/risk_mvp/dataset48_parameter_search_v1/rigid_asset_coverage.json)。',
              '脆筒单凸包在轴线上的 4 个抽样点均为碰撞内部；强制分解的 15 个凸体在这 4 点均为空。这只检查少量点位，不等于整个空腔或实际手指接触已验证。[空腔点检查](../outputs/risk_mvp/dataset48_parameter_search_v1/cone_cavity_probe.json)。',
              '纸筒强制分解得到 7 个凸体，轴线 4 个抽样点均为空；同样不能据此确认壁厚和手指接触。[纸筒点检查](../outputs/risk_mvp/dataset48_parameter_search_v1/tube_cavity_probe.json)。',
              '', '相关代码：[刚体搜索](../scripts/search_48_rigid_pose_force.py) · [软体与翻转检查](../scripts/verify_48_soft_inversion.py) · [结果汇总](../scripts/report_48_parameter_search_v1.py)。软体各组的完整参数在各自 `summary.json` 的 `config` 中。[参数读回核查](../outputs/risk_mvp/dataset48_parameter_search_v1/parameter_readback_audit.json) 对刚体检查重置后的质量、接触摩擦；对软体检查配置质量、弹性模量和按求解器规则计算的指腹接触摩擦，并非现实测量。']
    for progress_name in ('expansion_progress.json','nonconvex_expansion_progress.json','soft_expansion_progress.json'):
        p=OUT/progress_name
        if not p.exists():continue
        progress=json.loads(p.read_text())
        incomplete=[]
        for r in progress['runs']:
            if r['status'] in ('complete','existing_complete'):continue
            if r['status']=='skipped_existing' and any(x['object']==r['id'] and x['source'].startswith('soft_expand_') for x in result):continue
            incomplete.append(r)
        if incomplete:
            messages=[]
            for r in incomplete:
                retried=any(x['object']==r['id'] and '_retry' in x['source'] for x in result)
                messages.append(f"{r['id']} {r['status']}"+('（单环境重试已有结果）' if retried else ''))
            lines += ['',f"`{progress_name}` 中需要关注的原始运行状态："+'；'.join(messages)+'。']
    DOC.write_text('\n'.join(lines)+'\n')
    print('wrote',DOC,'records',len(result))


if __name__ == '__main__':main()
