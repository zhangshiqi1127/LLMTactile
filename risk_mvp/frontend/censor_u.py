"""censor-U：冻结 S 的五个成员，按成员间分歧调整施力上限分位数。"""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from risk_mvp.frontend import (censor_k as K, censor_l as L, censor_p as P, censor_q as Q,
                               censor_r as R, censor_s as S, censor_t as T, slip_reflex as FB)

OUT = Path('outputs/risk_mvp/censor_U')
BASE = Path('tmp-censor-T-results/censor_T')


def schedule(spread, train_ids):
    """训练物体的经验百分位，平局用中间名次。分歧小取高分位，范围 10% 至 30%。"""
    train = np.array([spread[o] for o in train_ids])
    if not len(train) or not np.isfinite(list(spread.values())).all():
        raise ValueError('无有效分歧数据')
    return {o: round(.30 - .20 * (np.mean(train < v) + .5*np.mean(train == v)), 8)
            for o, v in spread.items()}


@torch.no_grad()
def members():
    P.require_5090()
    # 仅加载原机在 S 训练时保存的本地检查点。先验证与 S 的归档预测一致。
    ckpt = torch.load(S.OUT/'translator.pt', map_location='cpu', weights_only=False)
    ens = ckpt['ensemble']
    grades = K.read(P.GRADES)
    info = K.read(T.PRIOR.parent/'features.json')
    encoding = K.read(T.PRIOR.parent/'encoding.json')
    if (len(ens.nets) != 5 or ckpt['semantic_inputs'] != encoding or ckpt['grades'] != grades
            or set(ckpt['objects']) != set(T.D.split()['d52_train'])):
        raise ValueError('检查点与 S 的训练记录不一致')
    card = S.card_builder(encoding)
    ids = sorted(grades)
    samples = []
    with patch.object(P.C, 'GRADES', P.LEVELS):
        for o in ids:
            c = card(o, grades[o], info[o]['mass_kg'], info[o]['extent_m'])
            samples.append(dict(obj=dict(oid=o, group='all', variant=None), cards=c, rows=[], arc_rows=[]))
    # 复核时沿用 S 导出预测时的 CPU 格式。只做前向计算，不训练。
    props = K.read(T.PRIOR)
    for o, sample in zip(ids, samples):
        m, sd, d, dd, _, _ = ens.params([sample], 1)
        med = np.exp((m[0]+d[0, 0]).item())
        sigma = (sd[0]**2+dd[0, 0]**2).sqrt().item()
        if abs(med-props[o]['safe_force_N'][0]) > .001 or abs(sigma-props[o]['sigma_log']) > .0002:
            raise ValueError(f'{o} 与 S 的预测不一致')
    cards, valid, gp, *_ = P.CB.batch(samples, ens.gpri, None, 1)
    outputs = []
    for net in ens.nets:
        (m, _, d, _), _ = P.CB.net_params(net, cards, valid, gp)
        outputs.append((m+d[:, 0]).double().numpy())
    return dict(zip(ids, np.stack(outputs, axis=1)))


def cap(p):
    raw = FB.belief_quantile(p['safe_force_N'], p['sigma_log'], p['cap_quantile'])
    return min(FB.FMAX_N, R.FACTOR * raw)


class Adaptive(FB.FBLoop):
    def __init__(self, *args, props, **kwargs):
        super().__init__(*args, props=props, **kwargs)
        if self.q != 'moduleB_fb_q':
            raise ValueError('只允许与 T 相同的分力器')
        # need_loop 随后按手型比例和 min(防滑需求, 新上限) 重算合拢、预加载和分力下限。
        self.q_hi = cap(props)
        self.cap_quantile = props['cap_quantile']

    def summary(self, e):
        return dict(super().summary(e), cap_quantile=self.cap_quantile)


def prepare(root):
    P.require_5090()
    root.mkdir(parents=True, exist_ok=True)
    logs = members()
    spread = {o: float(np.std(v)) for o, v in logs.items()}
    qs = schedule(spread, T.D.split()['d52_train'])
    props = K.read(T.PRIOR)
    original = K.read(BASE/'run.json')
    if original['prior'] != K.digest(T.PRIOR) or original['need'] != K.digest(L.SOURCE/'need.json'):
        raise ValueError('T 的先验或防滑参数变化')
    prior = root/'adaptive.json'
    K.freeze(prior, {o: dict(p, cap_quantile=qs[o]) for o,p in props.items()})
    stamp = dict(script=K.digest(__file__), checkpoint=K.digest(S.OUT/'translator.pt'), factor=R.FACTOR)
    if original['script'] != K.digest(Q.__file__) or K.read(BASE/'comparison_inputs.json')['script'] != K.digest(T.__file__):
        raise ValueError('与 T 的脚本不一致')
    for split in L.JOBS:
        T.paired(BASE, split)
        stamp[split] = K.digest(BASE/'eval'/f'{L.BASE}_{split}'/'results.json')
    K.freeze(root/'comparison_inputs.json', stamp)
    with patch.object(Q, 'PRIOR', prior):
        Q.prepare(root)
    with (root/'caps.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['object','name','split','spread','quantile','T_cap','U_cap',*[f'median_{i}' for i in range(5)]])
        names = T.D.all_objects()
        for split, ids in T.D.split().items():
            for o in ids:
                p = props[o]
                writer.writerow([o,names[o]['name'],split,spread[o],qs[o],cap(dict(p,cap_quantile=.2)),
                                 cap(dict(p,cap_quantile=qs[o])),*np.exp(logs[o])])


def paired(root, split):
    ref = T.paired(BASE, split)[1]
    prior = root/'adaptive.json'
    props = K.read(prior)
    with patch.object(Q, 'PRIOR', prior), patch.object(Q.need_force, 'cap_N', cap):
        rows = Q.paired(root, split)
    for a, b in zip(ref, rows, strict=True):
        x, y = a['attempts'][0], b['attempts'][0]
        fm = y['force_module']
        if (x['plan'] != y['plan'] or fm['cap_quantile'] != props[b['object']]['cap_quantile']
                or max(fm['max_forces'].values()) > fm['q_hi_N']+.002):
            raise ValueError(f"{b['object']} {b['layout']} 配对或上限错误")
    return ref, rows


def worker(root, split):
    P.require_5090()
    with (patch.object(Q, 'PRIOR', root/'adaptive.json'), patch.object(FB, 'FBLoop', Adaptive),
          patch.object(Q.need_force, 'cap_N', cap)):
        Q.worker(root, split)
    paired(root, split)


def report(root):
    runs = {'K': [], 'T': [], 'U': []}
    for split in L.JOBS:
        t, u = paired(root, split)
        runs['K'].extend(L.baseline(split))
        runs['T'].extend(t)
        runs['U'].extend(u)
    # 仅汇总时读历史判损阈值。区分上限偏高与最终实际压坏。
    subsets = {'high_disagreement': set(), 'low_disagreement': set()}
    for i, row in enumerate(runs['U']):
        q = row['attempts'][0]['force_module']['cap_quantile']
        subsets['high_disagreement' if q < .2 else 'low_disagreement'].add(i)
    L.write_report(root, runs, subsets)
    splits = T.D.split()
    names = {o:v['name'] for o,v in T.D.all_objects().items()}
    groups = {**splits, 'all':tuple(names), 'test_other17':set(splits['d52_test'])-T.FOCUS}
    for split, ids in splits.items():
        for label, indices in subsets.items():
            selected = {runs['T'][i]['object'] for i in indices} & set(ids)
            if selected:
                groups[split+'_'+label] = selected
    groups.update({o:(o,) for o in names})
    table = []
    lines = ['以下只比较 T 和 U。次数及变化（百分点）。']
    for label, ids in groups.items():
        t, u = [[r for r in runs[m] if r['object'] in ids] for m in ('T','U')]
        a, b = K.stats(t), K.stats(u)
        row = dict(group=label, name=names.get(label,''), n=len(t), **L.transitions(t,u))
        line = [label]
        for method, batch in [('T', t), ('U', u)]:
            attempts = [r['attempts'][0] for r in batch]
            row[method+'_cap_above_threshold'] = sum(a['force_module']['q_hi_N'] > a['threshold_N'] for a in attempts)

        for key, text in [('held','无损拿住'), ('broke','压坏'), ('dropped','掉落'), ('missed','未抓到')]:
            diff = 100*(b[key]-a[key])/len(t)
            row.update({'T_'+key:a[key], 'U_'+key:b[key], key+'_pp':round(diff,3)})
            line.append(f'{text} {a[key]}→{b[key]} ({diff:+.2f})')
        table.append(row)
        if label not in names:
            lines.append('  '.join(line))
    with (root/'T_vs_U.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    with (root/'summary.txt').open('a') as f:
        print(*lines, sep='\n', file=f)
    print(*lines, sep='\n')


def run(root):
    prepare(root)
    L.run_batches(root, 'risk_mvp.frontend.censor_u', prefix=L.BASE)
    report(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('run', 'report', 'worker'):
        cmd = sub.add_parser(command)
        cmd.add_argument('--out', type=Path, default=OUT)
        if command == 'worker':
            cmd.add_argument('split', choices=L.JOBS)
    args = parser.parse_args()
    if args.command == 'worker':
        worker(args.out, args.split)
    elif args.command == 'report':
        report(args.out)
    else:
        run(args.out)
