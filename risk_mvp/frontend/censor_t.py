"""censor-T：只把 R 的损伤先验换成 S，复用 R 的 10% 余量与首次抓取条件。"""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

from risk_mvp.frontend import censor_k as K, censor_l as L, censor_q as Q, censor_r as R, dataset52 as D

OUT = Path('outputs/risk_mvp/censor_T')
SOURCE = Path('tmp-censor-R-results/censor_R')
PRIOR = Path('tmp-censor-S-results/censor_S/translator.json')
FOCUS = {'ds_ext_003_corn', 'ds_new_18'}


def prepare(root):
    with patch.object(Q, 'PRIOR', PRIOR):
        Q.prepare(root)  # 首先检查 RTX 5090，随后核对网格、质量、K 的参数并复制 S 的预测。
    old = K.read(SOURCE/'run.json')
    margin = K.read(SOURCE/'margin.json')
    current = K.read(root/'run.json')
    if (old['need'] != current['need'] or old['script'] != current['script']
            or old['prior'] != K.digest(Q.PRIOR) or margin['script'] != K.digest(R.__file__)
            or margin['factor'] != R.FACTOR or margin['q'] != R.S.Q_CAP):
        raise ValueError('与 R 的分力参数或脚本不一致')
    stamp = dict(script=K.digest(__file__), margin=margin, prior=K.digest(PRIOR))
    for split in L.JOBS:
        R.paired(SOURCE, split)
        stamp[split] = K.digest(SOURCE/'eval'/f'{L.BASE}_{split}'/'results.json')
    K.freeze(root/'comparison_inputs.json', stamp)


def worker(root, split):
    with patch.object(Q, 'PRIOR', PRIOR):
        R.worker(root, split)  # R 的 5090 检查、10% 余量及与 K 的配对检查
    paired(root, split)


def paired(root, split):
    ref = R.paired(SOURCE, split)
    with patch.object(Q, 'PRIOR', PRIOR):
        new = R.paired(root, split)
    for a, b in zip(ref, new, strict=True):
        x, y = a['attempts'][0], b['attempts'][0]
        if (x['plan'] != y['plan'] or x['force_module']['need_N'] != y['force_module']['need_N']
                or abs(x['threshold_N'] - y['threshold_N']) > 1e-9):
            raise ValueError(f"{split} {a['object']} {a['layout']} 与 R 不匹配")
    return ref, new


def report(root):
    runs = {'K': [], 'R': [], 'T': []}
    for split in K.SEEDS:
        r, t = paired(root, split)
        runs['K'].extend(L.baseline(split))
        runs['R'].extend(r)
        runs['T'].extend(t)
    L.write_report(root, runs)
    # 另列 R → T 的逐物体变化，检查收益是否集中在玉米和小食品盒。
    splits = D.split()
    names = {o: item['name'] for o, item in D.all_objects().items()}
    groups = {**splits, 'all': tuple(names), 'test_other17': set(splits['d52_test']) - FOCUS}
    groups.update({o: (o,) for o in names})
    table = []
    lines = ['以下只对比 R 和 T。数字为首次抓取次数，变化为百分点。']
    for group, ids in groups.items():
        r, t = [[row for row in runs[m] if row['object'] in ids] for m in ('R', 'T')]
        a, b = K.stats(r), K.stats(t)
        row = dict(group=group, name=names.get(group, ''), n=len(r), **L.transitions(r, t))
        line = [group]
        for key, label in [('held', '无损拿住'), ('broke', '压坏'), ('dropped', '掉落'), ('missed', '没抓到')]:
            delta = 100*(b[key]-a[key])/len(r)
            row.update({'R_'+key:a[key], 'T_'+key:b[key], key+'_pp':round(delta, 3)})
            line.append(f'{label} {a[key]}→{b[key]} ({delta:+.2f})')
        table.append(row)
        if group not in names:
            lines.append('  '.join(line))
    with (root/'R_vs_T.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    with (root/'summary.txt').open('a') as f:
        print(*lines, sep='\n', file=f)
    print(*lines, sep='\n')


def run(root):
    prepare(root)
    L.run_batches(root, 'risk_mvp.frontend.censor_t', prefix=L.BASE)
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
