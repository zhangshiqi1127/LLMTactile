"""censor-L：只改变每指目标力上限。Oracle 只用于仿真诊断。"""
import argparse
import csv
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from risk_mvp import objects
from risk_mvp.frontend import censor_k as K, dataset52, eval_stages, harness as H, need_force, slip_reflex as S

SOURCE = Path('tmp-censor-K-results/censor_K')
OUT = Path('outputs/risk_mvp/censor_L')
BASE = 'O02_need_alloc'
JOBS = ('d52_test', 'd52_train')
LATE = ('lost_lift', 'lost_hold')


def baseline(split):
    return K.records(SOURCE/'eval'/f'{BASE}_{split}', BASE, split)


def cap_loop(need, fraction=1.):
    """保持 K 的风险代价、分力器和防滑需求力。只将标量上限改成逐摆放上限。"""
    class CapLoop(need_force.need_loop(need)):
        def __init__(self, *args, thresholds, **kwargs):
            super().__init__(*args, **kwargs)
            if self.q != 'moduleB_fb_q':
                raise ValueError('仅支持 K 的无滑移收紧模式')
            self.predicted_cap = self.q_hi
            t = np.asarray(thresholds, float)
            if t.shape != (self.E,) or not np.all(np.isfinite(t) & (t > 0)):
                raise ValueError('每个摆放必须有独立的正损伤阈值')
            self.caps = np.minimum(fraction * t, S.FMAX_N)
            # 还原 K 的手型比例，按新上限重新截断同一个需求力，再写入合拢和预加载目标。
            ratio = self.base_floor / self.q_lo
            self.floors = np.minimum(self.need, self.caps)
            self.base_floor = self.floors[:, None] * ratio
            self.start[:] = self.base_floor
            for i, finger in enumerate(self.fingers):
                self.targets[finger][:] = self.start[:, i]
            # 无滑移收紧时 update 只裁剪已逐行限幅的 base_floor。求解时传入各自的硬上限。
            self.q_hi = S.FMAX_N

        def _solve(self, e, R, k, floor=None):
            self.q_hi = float(self.caps[e])
            try:
                return super()._solve(e, R, k, floor)
            finally:
                self.q_hi = S.FMAX_N

        def summary(self, e):
            row = super().summary(e)
            row.update(cap_mode='oracle', cap_fraction=fraction, predicted_cap_N=round(self.predicted_cap, 3),
                       q_hi_N=round(float(self.caps[e]), 3), q_lo_N=round(float(self.floors[e]), 3),
                       over_cap=bool(self.need > self.caps[e]))
            return row
    return CapLoop


def verify_layouts(split):
    """在启动仿真之前确认此版本能重现 K 的物体顺序、摆放和判损阈值。"""
    expected = K.signature(baseline(split))
    generated = [(o, x['layout'], round(x['yaw_deg'], 1), round(x['mu'], 3),
                  round(x['mass_factor'], 3), x['threshold_N'])
                 for o in dataset52.split()[split] for x in H.layouts(o, K.LAYOUTS, K.SEEDS[split])]
    for a, b in zip(expected, generated, strict=True):
        if a[:5] != b[:5] or abs(a[5] - b[5]) > 1e-9:
            raise ValueError(f'无法重现 K 的摆放或阈值：{a[:2]}')


def run_group(root, split, fraction=1.):
    dataset52.install(root/'manifest.json')
    verify_layouts(split)
    K.censor_c.install_sustained()
    loop = cap_loop(K.read(SOURCE/'need.json'), fraction)
    old_mesh = objects.mesh_path

    def mesh(oid, root_dir=objects.ASSETS):
        return old_mesh(oid, root/'assets' if oid == K.BERRY else root_dir)

    def check_assets(ids):
        for oid in ids:
            if not mesh(oid).is_file():
                raise FileNotFoundError(mesh(oid))

    class Runner(H.SimRunner):
        def run(self, plans, on_phase_end=None):
            # 每个手型分批运行时仍分配完整的 E 个环境，按原环境索引取阈值。
            caps = [lay['threshold_N'] for lay in self.lays]
            with patch.object(S, 'FBLoop', partial(loop, thresholds=caps)):
                return super().run(plans, on_phase_end)

    out = root/'eval'/f'oracle_{split}'
    argv = ['eval_stages.py', 'run', '--policy', K.agent_O02.__file__, '--split', split,
            '--seed', str(K.SEEDS[split]), '--layouts', str(K.LAYOUTS), '--damage',
            '--hold', 'moduleB_fb_q', '--astra', str(SOURCE/'props/translator.json'), '--out', str(out)]
    with (patch.object(objects, 'mesh_path', mesh), patch.object(objects, 'download', check_assets),
          patch.object(H, 'SimRunner', Runner), patch.object(H, 'MAX_ATTEMPTS', 1), patch.object(sys, 'argv', argv)):
        eval_stages.main()
    paired(root, split, fraction)


def paired(root, split, fraction=1.):
    rows = K.records(root/'eval'/f'oracle_{split}', BASE, split)
    for ref, row in zip(baseline(split), rows, strict=True):
        a, b = ref['attempts'][0], row['attempts'][0]
        x, y = a['force_module'], b['force_module']
        cap = min(S.FMAX_N, fraction * a['threshold_N'])
        if (any(ref[k] != row[k] for k in ('object', 'layout', 'yaw_deg', 'mass_factor', 'mu'))
                or abs(a['threshold_N']-b['threshold_N']) > 1e-9 or a['plan'] != b['plan']
                or y['cap_mode'] != 'oracle' or y.get('cap_fraction', 1.) != fraction
                or y['predicted_cap_N'] != x['q_hi_N']
                or max(y['max_forces'].values()) > cap + .002
                or y['need_N'] != x['need_N'] or abs(y['q_hi_N']-cap) > .00051
                or abs(y['q_lo_N']-min(cap, x['need_N'])) > .0011 or y['slip_tightens'] != 0):
            raise ValueError(f"oracle {row['object']} {row['layout']} 与 K 不配对或上限不符")
    return rows


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    inputs = K.read(SOURCE/'inputs.json')
    frozen = K.read(SOURCE/'frozen.json')
    rev = (SOURCE/'revision.txt').read_text().splitlines()[0]
    # K 之后网球判损区间有更新。只在输出目录恢复版本，不改工作树中的清单。
    manifest = root/'manifest.json'
    manifest.write_bytes(subprocess.check_output(['git', 'show', f'{rev}:dataset_release/52/manifest.json']))
    berry = K.prepare_berry(root/'assets')
    paths = [manifest, dataset52.SPLIT_FILE, Path(K.agent_O02.__file__), *map(Path, H.LOCKED)]
    paths += [Path('risk_mvp')/f'{name}.py' for name in ('damage', 'allocator')]
    paths += [Path(__file__).with_name(name+'.py') for name in
              ('censor_k', 'pose_select_b', 'dataset52', 'phone15', 'grasp_need', 'kin', 'censor_c',
               'need_force', 'slip_reflex')]
    for p in paths:
        if K.digest(p) != inputs[p.name]:
            raise ValueError(f'与 K 的冻结版本不同：{p}')
    for filename in ('props/translator.json', 'need.json'):
        if K.digest(SOURCE/filename) != frozen[filename]:
            raise ValueError(f'K 的参数不符：{filename}')
    for oid in dataset52.all_objects(manifest):
        mesh = berry if oid == K.BERRY else objects.mesh_path(oid)
        if K.digest(mesh) != inputs[oid]:
            raise ValueError(f'与 K 的网格不同：{mesh}')
    K.kin.model().link_points()
    stamp = {'script': K.digest(__file__), 'inputs': K.digest(SOURCE/'inputs.json'),
             'frozen': K.digest(SOURCE/'frozen.json')}
    for split in K.SEEDS:
        stamp[split] = K.digest(SOURCE/'eval'/f'{BASE}_{split}'/'results.json')
    K.freeze(root/'inputs.json', stamp)


def transitions(ref, rows):
    counts = {}
    for name, outcome in (('held', 'held'), ('broke', 'broke')):
        counts[name+'_gained'] = sum(a['first'] != outcome and b['first'] == outcome
                                     for a, b in zip(ref, rows, strict=True))
        counts[name+'_lost'] = sum(a['first'] == outcome and b['first'] != outcome
                                   for a, b in zip(ref, rows, strict=True))
    return counts


def report(root):
    runs = {'K': [], 'oracle': []}
    for split in K.SEEDS:
        runs['K'].extend(baseline(split))
        runs['oracle'].extend(paired(root, split))
    write_report(root, runs)


def write_report(root, runs, subsets_by_name=None):
    catalog = K.read(dataset52.SPLIT_FILE)
    meta = {o['id']: o for group in ('train', 'test') for o in catalog[group]}
    groups = {**dataset52.split(), 'all': tuple(meta), **{o: (o,) for o in meta}}
    lines = ['首次抓取，软体按刚体仿真，按持续力判损。新增与减少均相对同一摆放的 K。',
             '分组 方法 n 无损拿住 压坏 掉落 未抓到 中止 新增拿住 失去拿住 新增压坏 避免压坏']
    table = []
    for group, ids in groups.items():
        indices = [i for i, r in enumerate(runs['K']) if r['object'] in ids]
        subsets = {'all': indices}
        if group not in meta:
            # 分层只看 K 的结果，避免新控制器改变分组。
            for flag, label in [(True, 'late_over_cap'), (False, 'late_with_room')]:
                subsets[label] = [i for i in indices if runs['K'][i]['first'] in LATE and
                                  runs['K'][i]['attempts'][0]['force_module']['over_cap'] == flag]
            for label, members in (subsets_by_name or {}).items():
                subsets[label] = [i for i in indices if i in members]
        for subset, ii in subsets.items():
            if not ii:
                continue
            ref = [runs['K'][i] for i in ii]
            for mode, run in runs.items():
                rows = [run[i] for i in ii]
                s = K.stats(rows)
                diff = transitions(ref, rows)
                obj = meta.get(group, {})
                table.append(dict(group=group, subset=subset, name=obj.get('name', ''),
                                  soft_as_rigid=obj.get('deformable', ''), method=mode, **s, **diff))
                if group not in meta:
                    rates = ' '.join(f"{s[n]}({s[n+'_pct']:.2f}%)" for n in ('held', 'broke', 'dropped', 'missed'))
                    changes = ' '.join(str(v) for v in diff.values())
                    lines.append(f"{group}/{subset} {mode} {s['n']} {rates} {s['abort']} {changes}")
    with (root/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    with (root/'pairs.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['object', 'name', 'layout', 'threshold_N', 'need_N', 'K_over_cap',
                         *[m+key for m in runs for key in ('_cap_N', '_peak_sustained_N', '_outcome')]])
        for pair in zip(*runs.values(), strict=True):
            ref = pair[0]
            att = ref['attempts'][0]
            fm = att['force_module']
            row = [ref['object'], meta[ref['object']]['name'], ref['layout'], att['threshold_N'],
                   fm['need_N'], fm['over_cap']]
            for r in pair:
                a = r['attempts'][0]
                # 判坏当步的持续力只记录在 damage_event 中。
                peak = max(max(a['max_finger_N'].values()), (a.get('damage_event') or {}).get('sustained_N', 0.))
                row.extend([a['force_module']['q_hi_N'], peak, r['first']])
            writer.writerow(row)
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')
    print(*lines, sep='\n')


def run(root):
    prepare(root)
    run_batches(root, 'risk_mvp.frontend.censor_l')
    report(root)


def run_batches(root, module, prefix='oracle'):
    failed = []
    for split in JOBS:
        out = root/'eval'/f'{prefix}_{split}'
        out.mkdir(parents=True, exist_ok=True)
        done = out/'done.txt'
        if done.exists() and (out/'results.json').exists():
            continue
        env = os.environ.copy()
        env.pop('FRONTEND_HOLDOUT', None)
        if split == 'd52_test':
            env['FRONTEND_HOLDOUT'] = '1'
        print('开始', split, flush=True)
        with (out/'run.log').open('a') as log:
            ret = subprocess.run([sys.executable, '-u', '-m', module,
                                  'worker', split, '--out', str(root)], env=env, stdout=log, stderr=subprocess.STDOUT)
        if ret.returncode:
            failed.append(split)
            print('失败', out/'run.log', flush=True)
        else:
            done.write_text('ok\n')
    if failed:
        sys.exit(f'未跑齐：{failed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('run', 'report', 'worker'):
        sub = commands.add_parser(command)
        sub.add_argument('--out', type=Path, default=OUT)
        if command == 'worker':
            sub.add_argument('job', choices=JOBS)
    args = parser.parse_args()
    if args.command == 'worker':
        run_group(args.out, args.job)
    elif args.command == 'report':
        report(args.out)
    else:
        run(args.out)
