"""pose-select-B：四种冻结策略，同一摆放只尝试一次。用 python -m risk_mvp.frontend.pose_select_b run 启动。"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from risk_mvp import objects
from risk_mvp.frontend import dataset52, grasp_need, harness, kin, phone15, pose_select
from risk_mvp.frontend.policies import agent_O02, pose_b

METHODS = ('D20', 'Random', 'O02', 'B')
SEEDS = {'d52_train': 5200, 'd52_test': 6200}
KS = (8, 4, 2)
LAYOUTS = 24
OUT = Path('outputs/risk_mvp/pose_select_B')
O02_MD5 = 'ec338727354a09e40a5ef002ef56bfc0'


BERRY = 'ph_strawberry'


def prepare_berry(root):
    # 本次运行单独转换新版，不覆盖其他任务已经准备好的缓存。
    e = dataset52.all_objects()[BERRY]
    if e['mass_g'] != 21.75 or e['bbox_mm'] != [40., 32., 33.]:
        raise ValueError('请核查新版草莓清单')
    glb = phone15.ROOT/e['glb']
    path = objects.mesh_path(BERRY, root)
    info = phone15.convert(BERRY, glb, e['bbox_mm'], assets=root)
    if not info['size_ok']:
        raise ValueError(info)
    return path


class Policy:
    def __init__(self, method):
        self.method = method
        self.log = []

    def plan(self, obs):
        if self.method == 'D20':
            # O02 保留了 D20 的完整 plan，唯一变化是改名为 baseline_plan。
            p, info = agent_O02.baseline_plan(obs), dict(index=0)
        elif self.method == 'Random':
            plans = pose_b.pose_options(obs)
            i = pose_select.pick_index(plans, 'random', obs)
            p, info = plans[i], dict(index=i)
        elif self.method == 'O02':
            choices = agent_O02.candidates(obs)
            i = min(range(len(choices)), key=lambda j: choices[j][1])
            p, info = choices[i][0], dict(index=i)
        else:
            p, info = pose_b.select(obs)
        self.log.append(dict(candidate=pose_b.NAMES[info['index']], **info))
        return p


def validate(data, split, k):
    expected = {(o, i) for o in dataset52.split()[split] for i in range(LAYOUTS)}
    records = data['records']
    if (data['split'], data['seed'], data['hold_k'], data['hold'], data['damage']) != (
            split, SEEDS[split], k, 'sufficient', False):
        raise ValueError('划分、种子、力或判损设置不一致')
    if len(records) != len(expected) or {(r['object'], r['layout']) for r in records} != expected:
        raise ValueError('摆放缺失或重复')
    for r in records:
        if (r['n_attempts'] != 1 or r['first'] != r['final'] or
                r['first'] in ('policy_error', 'invalid_plan', 'broke', 'abort')):
            raise ValueError(f"检查 {r['object']} / {r['layout']} 的执行记录")
    return [(r['object'], r['layout'], r['yaw_deg'], r['mu'], r['mass_factor']) for r in records]


def one(root, method, split, k):
    out = root/split/method/f'k{k}'
    out.mkdir(parents=True, exist_ok=True)
    policy = Policy(method)
    path = agent_O02.__file__ if method in ('D20', 'O02') else pose_b.__file__
    original_path = objects.mesh_path
    berry = original_path(BERRY, root/'assets')

    def mesh_path(oid, root=objects.ASSETS):
        return berry if oid == BERRY else original_path(oid, root)

    with (patch.object(objects, 'mesh_path', mesh_path), patch.object(harness, 'MAX_ATTEMPTS', 1),
          patch.object(harness, 'hold_forces', pose_select.tight_forces),
          patch.object(harness, 'load_policy', return_value=policy)):
        dataset52.main(['eval', '--', 'run', '--policy', path, '--split', split, '--seed', str(SEEDS[split]),
                        '--layouts', str(LAYOUTS), '--hold', 'sufficient', '--hold-k', str(k), '--out', str(out)])
    result = out/'results.json'
    data = json.loads(result.read_text())
    validate(data, split, k)
    for row, info in zip(data['records'], policy.log, strict=True):
        row['selection'] = info
    data.update(method=method, force_rule='tight', force_min_n=pose_select.FORCE_MIN_N,
                policy_entry={'D20': 'baseline_plan', 'O02': 'plan', 'Random': 'pose_options + random',
                              'B': 'select'}[method])
    result.write_text(json.dumps(data, ensure_ascii=False, indent=1)+'\n')


def stats(records):
    counts = Counter(r['first'] for r in records)
    n = len(records)
    dropped = sum(counts[key] for key in phone15.LOST)
    return dict(n=n, held=counts['held'], rate=round(100*counts['held']/n, 3), dropped=dropped,
                missed=n-counts['held']-dropped, **{key: counts[key] for key in harness.OUTCOMES if key != 'held'},
                fallback=sum(r['selection'].get('fallback', False) for r in records),
                **{'pick_'+name: sum(r['selection']['candidate'] == name for r in records) for name in pose_b.NAMES})


def report(root):
    catalog = json.loads(dataset52.SPLIT_FILE.read_text())
    objects = {o['id']: o for group in ('train', 'test') for o in catalog[group]}
    rows, lines = [], ['首次拿住率（%），软体按刚体仿真，不判损。每件每档 24 次。',
                       '范围 档位 D20 Random O02 B B-D20(百分点) B-O02(百分点)']
    layouts, totals = {}, {}
    for k in KS:
        runs = {method: [] for method in METHODS}
        for split in SEEDS:
            for method in METHODS:
                data = json.loads((root/split/method/f'k{k}'/'results.json').read_text())
                signature = validate(data, split, k)
                if (data['method'] != method or data['force_rule'] != 'tight' or
                        data['force_min_n'] != pose_select.FORCE_MIN_N or
                        layouts.setdefault(split, signature) != signature):
                    raise ValueError(f'{split}/{method}/k{k} 条件不一致')
                runs[method].extend(data['records'])
        groups = {**dataset52.split(), 'all': tuple(objects)}
        groups.update({o: (o,) for o in objects})
        for label, ids in groups.items():
            entry = objects.get(label, {})
            rates = []
            for method, records in runs.items():
                s = stats([r for r in records if r['object'] in ids])
                rows.append(dict(group=label, name=entry.get('name', ''), soft_as_rigid=entry.get('deformable', ''),
                                 k=k, method=method, **s))
                rates.append(s['rate'])
            if label not in objects:
                totals.setdefault(label, []).append(rates)
            if label not in objects or k == 8:
                lines.append(f'{label} {k} ' + ' '.join(f'{x:.2f}' for x in rates) +
                             f' {rates[3]-rates[0]:+.2f} {rates[3]-rates[2]:+.2f}')
    for label, levels in totals.items():
        avg = [sum(v)/len(v) for v in zip(*levels)]
        lines.append(f'{label} 三档均值 ' + ' '.join(f'{x:.2f}' for x in avg) +
                     f' {avg[3]-avg[0]:+.2f} {avg[3]-avg[2]:+.2f}')
    with (root/'metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')
    print(*lines, sep='\n')


def run(root):
    if os.environ.get('FRONTEND_HOLDOUT') != '1':
        sys.exit('正式评价需设置 FRONTEND_HOLDOUT=1')
    if harness.file_md5(agent_O02.__file__) != O02_MD5:
        sys.exit('O02 版本不符')
    root.mkdir(parents=True, exist_ok=True)
    kin.model().link_points()  # 在启动 GPU 之前检查本机 XHand 网格
    catalog = dataset52.all_objects()
    berry = prepare_berry(root/'assets')
    sources = [Path(p) for p in (__file__, pose_b.__file__, agent_O02.__file__, pose_select.__file__,
                                 kin.__file__, grasp_need.__file__, phone15.__file__, phone15.MANIFEST,
                                 dataset52.__file__, dataset52.SPLIT_FILE, *harness.LOCKED)]
    stamp = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    for oid in catalog:
        mesh = berry if oid == BERRY else objects.mesh_path(oid)
        stamp[oid] = hashlib.sha256(mesh.read_bytes()).hexdigest()
    manifest = root/'frozen.json'
    if manifest.exists() and json.loads(manifest.read_text()) != stamp:
        sys.exit('冻结文件已变动，不能混用两版结果')
    manifest.write_text(json.dumps(stamp, indent=2)+'\n')
    failed = []
    for k in KS:
        for split in SEEDS:
            for method in METHODS:
                out = root/split/method/f'k{k}'
                if (out/'done.txt').exists() and (out/'results.json').exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                print('开始', out, flush=True)
                with (out/'run.log').open('w') as log:
                    proc = subprocess.run([sys.executable, '-m', 'risk_mvp.frontend.pose_select_b',
                                           'one', '--out', str(root), method, split, str(k)],
                                          stdout=log, stderr=subprocess.STDOUT)
                if proc.returncode:
                    failed.append(str(out))
                    print('失败', out, flush=True)
                else:
                    (out/'done.txt').write_text('ok\n')
    if failed:
        sys.exit('未完成，检查各目录 run.log：' + ', '.join(failed))
    report(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='cmd', required=True)
    for cmd in ('run', 'report', 'one'):
        sub = cmds.add_parser(cmd)
        sub.add_argument('--out', type=Path, default=OUT, required=cmd == 'one')
        if cmd == 'one':
            sub.add_argument('method', choices=METHODS)
            sub.add_argument('split', choices=SEEDS)
            sub.add_argument('k', type=int, choices=KS)
    a = parser.parse_args()
    if a.cmd == 'one':
        one(a.out, a.method, a.split, a.k)
    elif a.cmd == 'report':
        report(a.out)
    else:
        run(a.out)


if __name__ == '__main__':
    main()
