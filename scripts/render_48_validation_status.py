#!/usr/bin/env python3
"""List exactly which v8 candidate objects received isolated grasp checks."""
import json
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/risk_mvp/dataset48_parameter_pilot_v2'
DIAG=ROOT/'outputs/risk_mvp/dataset48_parameter_diagnostics_v1'
DOC=ROOT/'docs/dataset_48_validation_status_v1.md'


def maybe(path):return json.loads(path.read_text()) if path.exists() else None


def main():
    params=json.loads((ROOT/'docs/dataset_48_nominal_parameter_review_v8.json').read_text())['objects']
    searches=maybe(ROOT/'outputs/risk_mvp/dataset48_parameter_search_v1/analysis.json') or []
    rows=[]
    for o in params:
        ident=o['id']; a=maybe(OUT/'replay'/f'{ident}.json'); b=maybe(OUT/'archived_force'/f'{ident}.json')
        c=maybe(OUT/'force_sweep'/f'{ident}.json')
        status=[]
        if a:
            x=a['rows'][-1];status.append('旧姿态重分配：'+('抓住' if x['held'] else '未抓住'))
        if b:
            x=b['rows'][-1];status.append('固定旧目标力：'+('抓住' if x['held'] else '未抓住'))
        if c:status.append('已做力度扫描')
        if ident=='012_strawberry':
            d=maybe(OUT/'strawberry_frontend/comparison.json')
            if d:
                x=d['rows'][-1];status.append('后续旧姿态：'+('抓住' if x['held'] else '未抓住')+'；低阈值'+('触发' if x['v8_low']['broke'] else '未触发'))
        if ident=='bread_kaiser':
            d=maybe(OUT/'kaiser_legacy_replay/comparison.json')
            if d:status.append('新参数、旧软网格：'+('抓住' if d['cases'][1]['result']['envs'][0]['success'] else '未抓住'))
        if ident in ('bread_braid','bread_sesame_ring','bread_cinnamon_roll'):
            d=maybe(OUT/'bread_replays'/ident/'comparison.json')
            if d:
                old=d['cases'][0]['result']['envs'][0]['success'];new=d['cases'][-1]['result']['envs'][0]['success']
                note='（原记录触发虚拟损伤）' if not d['old_record']['safe_success'] else ''
                status.append('单环境旧条件'+('抓住' if old else '未复现')+note+'；新候选网格'+('抓住' if new else '未抓住'))
            d=maybe(OUT/'bread_batch_replays'/ident/'comparison.json')
            if d:
                idx=d['historical_record']['env'];old=d['cases'][0]['result']['envs'][idx];x=d['cases'][-1]['result']['envs'][idx]
                status.append('12 环境旧条件：'+('抓住' if old['success'] else '未复现')+'；旧网格新参数：'+('抓住' if x['success'] else '未抓住'))
        if ident=='new_27':status.append('蛋糕 FEM：有一次抓住；损伤上限代理触发')
        if ident=='new_30':status.append('实心果冻近似：两个姿态未抓住，单元翻转待解决')
        if ident in ('new_25','new_31'):
            status.append('已做简化静态按压检查')
        scan=[r for r in searches if r['object']==ident and r['source']!='tomato_can_mu08_control']
        if scan:
            held=[r for r in scan if r['held']]
            low_safe=sum(r['threshold_results'][0]=='未触发（保守界）' for r in held)
            status.append(f'姿态力度搜索：{len(scan)} 条，抓住 {len(held)}，低阈值保守未触发 {low_safe}')
        extra = {
            'new_01': [('banana_yaw90', '90° 姿态')],
            'new_02': [('apple_yaw45', '45° 粗搜索'), ('apple_yaw45_refined', '45° 细搜索'), ('apple_yaw45_repeat', '45° 重复')],
            'new_03': [('orange_yawminus45', '-45° 姿态')],
            'new_12': [('compound_new_12_v2', '固定盒盖中心'), ('container_edge', '固定盒盖边缘'), ('container_raw_grasp', '非凸边缘')],
            'new_22': [('case_edge_detail', '固定盒盖细分解边缘'), ('case_raw_grasp', '非凸边缘')],
        }
        for folder,label in extra.get(ident, []):
            run=maybe(DIAG/folder/'summary.json')
            if run:
                rr=run['rows'];status.append(f"{label}：{len(rr)} 条，抓住 {sum(bool(r['success']) for r in rr)}")
        if ident in ('new_26','new_32'):
            folder={'new_26':'sponge_smooth_test','new_32':'stress_ball_smooth_test'}[ident]
            audit=maybe(DIAG/folder/'tet_volume_ratio_audit.json')
            if audit:
                status.append('平滑候选逐控制周期'+('采到翻转' if any(r['inverted'] for r in audit['rows']) else '未采到翻转'))
        if ident=='new_30':
            audit=maybe(DIAG/'jelly_refined_tet/tet_volume_ratio_audit.json')
            if audit:
                status.append('细化网格逐控制周期'+('采到翻转' if any(r['inverted'] for r in audit['rows']) else '未采到翻转')+'；最小体积比 '+f"{min(r['min_volume_ratio'] for r in audit['rows']):.3f}")
            sub=maybe(DIAG/'jelly_refined_substeps/substep_volume_audit.json')
            if sub and sub['rows']:
                status.append('3.5 N 环境逐物理步'+('采到翻转' if any(r['inverted'] for r in sub['rows']) else '未采到翻转')+'；仍有近塌缩')
        if ident=='new_27' and (DIAG/'cupcake_direct_impulse/direct_impulse_diagnostics.npz').exists():
            status.append('直接接触冲量与关节反推均出现高峰，详见后续独立诊断')
        rows.append(dict(id=ident,name=o['name'],group=o['group'],status=status or ['尚无本轮 XHand 抓取检查']))
    (OUT/'validation_status.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    lines=['# 48 物体验证进度','',f"结果汇总时间：{datetime.now().astimezone():%Y-%m-%d %H:%M %z}。",'',
      '以下只记录本轮隔离仿真是否做过代表性检查，**不表示物理参数已标定**。每项通常只有一个姿态 / 一次条件；“抓住”没有自动包含真实损伤验证。未列出的几何导入情况见 [资产准备](dataset_48_readiness.md)。', '',
      '[参数表 v8](dataset_48_nominal_parameter_review_v8.md) · [对照结果与限制](dataset_48_parameter_pilot_v2.md) · [姿态和力度搜索](dataset_48_parameter_search_v1.md) · [后续独立诊断](dataset_48_parameter_diagnostics_v1.md)', '',
      '| 类别 | 物体 | ID | 本轮检查 |', '|---|---|---|---|']
    for x in rows:lines.append(f"| {x['group']} | {x['name']} | `{x['id']}` | {'；'.join(x['status'])} |")
    lines+=['','所有 48 个参数候选仍为禁用状态；尺寸、质量和摩擦是候选值，12 个柔软物体的 E 需要通过 FEM 进一步检查；损伤阈值为假设区间。无本轮检查不等于资产缺失。']
    DOC.write_text('\n'.join(lines)+'\n');print('wrote',DOC)


if __name__=='__main__':main()
