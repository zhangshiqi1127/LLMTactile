"""censor-R：在 Q 的五级预测上限上预留 10% 控制余量。"""
import argparse
from pathlib import Path
from unittest.mock import patch

from risk_mvp.frontend import censor_k as K, censor_l as L, censor_q as Q, slip_reflex as S

OUT = Path('outputs/risk_mvp/censor_R')
SOURCE = Path('tmp-censor-Q-results/censor_Q')
FACTOR = .90
quantile = S.belief_quantile


def with_margin(safe_force_N, sigma, q):
    # 仅缩放预测的 20% 分位。原分力器随后再应用电机上限。
    value = quantile(safe_force_N, sigma, q)
    return FACTOR * value if q == S.Q_CAP else value


def prepare(root):
    Q.prepare(root)  # 首先检查 RTX 5090、K 的网格和固定参数。
    original = K.read(SOURCE/'run.json')
    current = K.read(root/'run.json')
    for key in ('prior', 'need', 'script'):
        if current[key] != original[key]:
            raise ValueError(f'与 Q 的输入不一致：{key}')
    stamp = dict(script=K.digest(__file__), factor=FACTOR, q=S.Q_CAP)
    for split in L.JOBS:
        Q.paired(SOURCE, split)
        stamp[split] = K.digest(SOURCE/'eval'/f'{L.BASE}_{split}'/'results.json')
    K.freeze(root/'margin.json', stamp)


def worker(root, split):
    # Q.worker 检查设备、恢复原判损清单、禁用重试，并校验实际分力上限。
    with patch.object(S, 'belief_quantile', with_margin):
        Q.worker(root, split)


def paired(root, split):
    with patch.object(S, 'belief_quantile', with_margin):
        rows = Q.paired(root, split)
    props = K.read(Q.PRIOR)
    for row in rows:
        prop = props[row['object']]
        cap = min(S.FMAX_N, FACTOR * quantile(prop['safe_force_N'], prop['sigma_log'], .2))
        fm = row['attempts'][0]['force_module']
        if abs(fm['q_hi_N'] - cap) > .00051 or max(fm['max_forces'].values()) > cap + .002:
            raise ValueError(f"{row['object']} / {row['layout']} 目标力上限不符")
    return rows


def report(root):
    runs = {'K': [], 'Q': [], 'R': []}
    changes = ['以下增减以 Q 为基线，逐次配对，单位为百分点。']
    for split in K.SEEDS:
        runs['K'].extend(L.baseline(split))
        runs['Q'].extend(Q.paired(SOURCE, split))
        runs['R'].extend(paired(root, split))
    for group, ids in {**Q.D.split(), 'all': Q.D.all_objects()}.items():
        q, r = [[row for row in runs[m] if row['object'] in ids] for m in ('Q', 'R')]
        diff = L.transitions(q, r)
        for key, label in [('held', '无损拿住'), ('broke', '压坏')]:
            gain, loss = diff[key+'_gained'], diff[key+'_lost']
            changes.append(f'{group} {label} {(gain-loss)*100/len(q):+.2f}（新增 {gain}，减少 {loss}）')
    subsets = {'Q_new_breaks': set(), 'Q_new_holds': set()}
    for i, (k, q) in enumerate(zip(runs['K'], runs['Q'], strict=True)):
        if k['first'] != 'broke' and q['first'] == 'broke':
            subsets['Q_new_breaks'].add(i)
        if k['first'] != 'held' and q['first'] == 'held':
            subsets['Q_new_holds'].add(i)
    L.write_report(root, runs, subsets)
    text = '\n'.join(changes)+'\n'
    with (root/'summary.txt').open('a') as f:
        f.write(text)
    print(text, end='')


def run(root):
    prepare(root)
    L.run_batches(root, 'risk_mvp.frontend.censor_r', prefix=L.BASE)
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
