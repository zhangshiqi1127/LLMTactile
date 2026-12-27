"""censor-Q：使用 P 的五级损伤先验，复用 K 的 O02、分力参数和逐摆放对照。"""
import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

from risk_mvp.frontend import censor_k as K, censor_l as L, censor_p as P, dataset52 as D, need_force

OUT = Path('outputs/risk_mvp/censor_Q')
PRIOR = Path('tmp-censor-P-results/censor_P/translator.json')


def prepare(root):
    gpu = P.require_5090()
    L.prepare(root)
    props = K.read(PRIOR)
    old = K.read(L.SOURCE/'props/translator.json')
    if props.keys() != old.keys() or any(p['mass_kg'] != old[o]['mass_kg'] for o, p in props.items()):
        raise ValueError('P 与 K 的物体或质量不同')
    K.freeze(root/'run.json', dict(gpu=gpu, script=K.digest(__file__), prior=K.digest(PRIOR),
                                   need=K.digest(L.SOURCE/'need.json')))
    (root/'props').mkdir(exist_ok=True)
    shutil.copyfile(PRIOR, root/'props/translator.json')
    shutil.copyfile(L.SOURCE/'need.json', root/'need.json')


def paired(root, split):
    out = root/'eval'/f'{L.BASE}_{split}'
    rows = K.records(out, L.BASE, split)
    props = K.read(PRIOR)
    if K.read(out/'results.json')['astra_props'] != {o: props[o] for o in D.split()[split]}:
        raise ValueError('未使用 P 的预测')
    if K.read(out/'need_used.json') != K.read(L.SOURCE/'eval'/out.name/'need_used.json'):
        raise ValueError('防滑力系数与 K 不一致')
    for ref, row in zip(L.baseline(split), rows, strict=True):
        a, b = ref['attempts'][0], row['attempts'][0]
        x, y = a['force_module'], b['force_module']
        cap = need_force.cap_N(props[row['object']])
        if (any(ref[k] != row[k] for k in ('object', 'layout', 'yaw_deg', 'mass_factor', 'mu'))
                or abs(a['threshold_N']-b['threshold_N']) > 1e-9 or a['plan'] != b['plan']
                or x['need_N'] != y['need_N'] or y['slip_tightens'] != 0
                or abs(y['q_hi_N']-cap) > .00051 or abs(y['q_lo_N']-min(cap, x['need_N'])) > .0011):
            raise ValueError(f"{split} {row['object']} {row['layout']} 配对失败")
    return rows


def worker(root, split):
    P.require_5090()
    if K.digest(root/'props/translator.json') != K.digest(PRIOR) or K.digest(root/'need.json') != K.digest(L.SOURCE/'need.json'):
        raise ValueError('冻结输入已变动')
    # need_force.run 内部会执行 dataset52.install；必须使用 K 当时的判损区间。
    install = D.install

    def install_original():
        objs = install(root/'manifest.json')
        L.verify_layouts(split)
        return objs

    with patch.object(D, 'install', install_original):
        K.worker(root, f'{L.BASE}:{split}')
    paired(root, split)


def report(root):
    old, new = [], []
    for split in K.SEEDS:
        old.extend(L.baseline(split))
        new.extend(paired(root, split))
    L.write_report(root, {'K': old, 'Q': new})


def run(root):
    prepare(root)
    L.run_batches(root, 'risk_mvp.frontend.censor_q', prefix=L.BASE)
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
