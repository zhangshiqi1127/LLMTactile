"""censor-M：仅在仿真中比较 K、真实阈值、真实阈值的 90%。"""
import argparse
from pathlib import Path

from risk_mvp.frontend import censor_k as K, censor_l as L

FRACTION = .9
SOURCE_L = Path('tmp-censor-L-results/censor_L')
OUT = Path('outputs/risk_mvp/censor_M')


def prepare(root):
    L.prepare(root)
    # 两份归档须来自同一个 K。复用 L 的评测入口，不启动任何基线回合。
    previous = K.read(SOURCE_L/'inputs.json')
    inputs = K.read(root/'inputs.json')
    for key in ('inputs', 'frozen', *L.JOBS):
        if inputs[key] != previous[key]:
            raise ValueError(f'L 与本次使用的 K 不一致：{key}')
    stamp = dict(script=K.digest(__file__), fraction=FRACTION)
    for split in L.JOBS:
        L.paired(SOURCE_L, split)
        stamp[split] = K.digest(SOURCE_L/'eval'/f'oracle_{split}'/'results.json')
    K.freeze(root/'comparison.json', stamp)


def report(root):
    runs = {'K': [], 'L': [], 'M': []}
    changes = ['M 相对 L，按同一摆放统计。']
    for split in K.SEEDS:
        runs['K'].extend(L.baseline(split))
        full = L.paired(SOURCE_L, split)
        margin = L.paired(root, split, FRACTION)
        runs['L'].extend(full)
        runs['M'].extend(margin)
        changes.append(compare(split, full, margin))
    changes.append(compare('all', runs['L'], runs['M']))
    # 子集由 K、L 预先定义。保留 M 的全部结果，包括没抓到和中止。
    new_breaks = {i for i, (before, after) in enumerate(zip(runs['K'], runs['L'], strict=True))
                  if before['first'] != 'broke' and after['first'] == 'broke'}
    L.write_report(root, runs, {'L_new_breaks': new_breaks})
    text = '\n'.join(changes) + '\n'
    with (root/'summary.txt').open('a') as f:
        f.write(text)
    print(text, end='')


def compare(group, full, margin):
    diff = L.transitions(full, margin)
    a, b = K.stats(full), K.stats(margin)
    return (f"{group} 无损拿住 {b['held_pct']-a['held_pct']:+.2f} 个百分点"
            f"（新增 {diff['held_gained']}，失去 {diff['held_lost']}），"
            f"压坏 {b['broke_pct']-a['broke_pct']:+.2f} 个百分点"
            f"（新增 {diff['broke_gained']}，避免 {diff['broke_lost']}）")


def run(root):
    prepare(root)
    L.run_batches(root, 'risk_mvp.frontend.censor_m')
    report(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('run', 'report', 'worker'):
        sub = commands.add_parser(command)
        sub.add_argument('--out', type=Path, default=OUT)
        if command == 'worker':
            sub.add_argument('job', choices=L.JOBS)
    args = parser.parse_args()
    if args.command == 'worker':
        L.run_group(args.out, args.job, FRACTION)
    elif args.command == 'report':
        report(args.out)
    else:
        run(args.out)
