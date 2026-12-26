"""冻结 O02，在 33 件物体上重训 ForceBelief，四组共用 52 件物体的新摆放。"""
import argparse
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from risk_mvp import objects
from risk_mvp.frontend import censor_c, dataset52, harness, kin, need_force, phone15
from risk_mvp.frontend.policies import agent_O02
from risk_mvp.frontend.pose_select_b import BERRY, O02_MD5, prepare_berry

OUT = Path('outputs/risk_mvp/censor_K')
J_GRADES = Path('tmp-censor-results/censor_J/astra/grades.json')
D20 = Path('tmp-grasp-results/dataset52_B/policy_agent.py.txt')
D20_MD5 = '32bfb1e4f1a81ac7157cd16f87e2cba3'
SEEDS = {'d52_train': 5300, 'd52_test': 6300}
COLLECT_SEED = 2
LAYOUTS = 24
METHODS = ('D20_need_alloc', 'O02_fixed2', 'O02_alloc_q10', 'O02_need_alloc')
LEVELS = {f'L{x:g}': x for x in censor_c.LEVELS}


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, stamp):
    if path.exists() and read(path) != stamp:
        raise ValueError(f'{path} 的输入已变化，不能混用结果')
    save(path, stamp)


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    if harness.file_md5(agent_O02.__file__) != O02_MD5 or harness.file_md5(D20) != D20_MD5:
        raise ValueError('O02 或 D20 与冻结版本不符')
    kin.model().link_points()
    paths = [__file__, agent_O02.__file__, D20, J_GRADES, dataset52.SPLIT_FILE, phone15.MANIFEST,
             *harness.LOCKED, 'risk_mvp/censor_bayes.py', 'risk_mvp/allocator.py', 'risk_mvp/damage.py']
    paths.extend(Path(__file__).with_name(f'{name}.py') for name in
                 ('dataset52', 'phone15', 'pose_select_b', 'kin', 'grasp_need', 'need_force', 'censor_c', 'slip_reflex'))
    stamp = {Path(p).name: digest(p) for p in paths}
    berry = prepare_berry(root/'assets')
    for oid in dataset52.all_objects():
        stamp[oid] = digest(berry if oid == BERRY else objects.mesh_path(oid))
    freeze(root/'inputs.json', stamp)
    (root/'D20.py').write_bytes(D20.read_bytes())


def grades(root):
    new = root/'astra'
    if not (new/'grades.json').exists():
        dataset52.main(['astra', '--', 'render', '--objects', BERRY, '--out', str(new)])
        dataset52.main(['censor', 'ask', '--photos', str(new/'photos'), '--objects', BERRY, '--out', str(new)])
    update = read(new/'grades.json')
    old = read(J_GRADES)
    if set(update) != {BERRY} or set(old) != set(dataset52.all_objects()):
        raise ValueError('易碎等级与 52 件清单不一致')
    old.update(update)
    save(root/'grades.json', old)


def records(out, method, split):
    """校验方法、布局、损伤判定和一次尝试，拒绝把策略错误计入物理失败。"""
    data = read(out/'results.json')
    collecting = method in LEVELS
    seed = COLLECT_SEED if collecting else SEEDS[split]
    md5 = D20_MD5 if method == 'D20_need_alloc' else O02_MD5
    hold = 'sufficient' if collecting or method == 'O02_fixed2' else 'moduleB_fb_q'
    if (data['split'], data['seed'], data['policy_md5'], data['damage'], data['hold']) != (
            split, seed, md5, True, hold):
        raise ValueError(f'{out} 运行参数不符')
    if hold == 'sufficient' and read(out/'level.json')['level'] != LEVELS.get(method, 2):
        raise ValueError(f'{out} 力档错误')
    ids = dataset52.split()[split]
    rows = data['records']
    if [(r['object'], r['layout']) for r in rows] != [(o, i) for o in ids for i in range(LAYOUTS)]:
        raise ValueError(f'{out} 物体或摆放不完整')
    for r in rows:
        if r['n_attempts'] != 1 or len(r['attempts']) != 1 or r['first'] != r['final']:
            raise ValueError(f'{out} 存在重试或缺失')
        a = r['attempts'][0]
        if (a['outcome'] != r['first'] or r['first'] in ('policy_error', 'invalid_plan') or
                'threshold_N' not in a or 'max_finger_N' not in a or a['broke'] != (r['first'] == 'broke')):
            raise ValueError(f"{out} {r['object']} / {r['layout']} 抓取记录错误")
        if hold == 'moduleB_fb_q':
            fb = a['force_module']
            if fb['mode'] != hold or ('over_cap' in fb) != method.endswith('need_alloc'):
                raise ValueError(f'{out} 分力器模式不符')
    return rows


def signature(rows):
    return [(r['object'], r['layout'], r['yaw_deg'], r['mu'], r['mass_factor'],
             r['attempts'][0]['threshold_N']) for r in rows]


def fit(root):
    data = root/'data'
    if {p.parent.name for p in data.glob('*/results.json')} != set(LEVELS):
        raise ValueError('训练目录必须恰好包含八档 O02 数据')
    reference = None
    for level in LEVELS:
        batch = signature(records(data/level, level, 'd52_train'))
        if reference is not None and batch != reference:
            raise ValueError(f'{level} 与其他训练档摆放或阈值不一致')
        reference = batch
    translator = root/'translator'
    grade_args = ['--grades', str(root/'grades.json')]
    dataset52.main(['censor', 'train', '--data', str(data), *grade_args,
                    '--prior', 'outcomes', '--out', str(translator)])
    dataset52.main(['censor', 'props', *grade_args, '--belief', str(translator/'belief.json'),
                    '--out', str(root/'props')])
    props = root/'props/translator.json'
    need_force.main(['fit', '--data', str(data), '--props', str(props), '--out', str(root/'need.json')])
    train_ids = set(dataset52.split()['d52_train'])
    if (set(read(root/'need.json')['objects']) != train_ids or
            {o for o, b in read(translator/'belief.json').items() if b['train']} != train_ids):
        raise ValueError('训练物体不匹配')
    if set(read(props)) != set(dataset52.all_objects()) or abs(read(props)[BERRY]['mass_kg'] - .02175) > 1e-7:
        raise ValueError('部署参数不全或草莓质量错误')


def grasp(root, method, split):
    collecting = method in LEVELS
    if collecting and split != 'd52_train':
        raise ValueError('采集只能使用训练物体')
    out = root/'data'/method if collecting else root/'eval'/f'{method}_{split}'
    policy = root/'D20.py' if method == 'D20_need_alloc' else agent_O02.__file__
    seed = COLLECT_SEED if collecting else SEEDS[split]
    args = ['run', '--policy', str(policy), '--split', split, '--seed', str(seed),
            '--layouts', str(LAYOUTS), '--damage', '--out', str(out)]
    if collecting or method == 'O02_fixed2':
        dataset52.main(['censor', 'run', '--level', str(LEVELS.get(method, 2)), '--', *args])
    else:
        args += ['--hold', 'moduleB_fb_q', '--astra', str(root/'props/translator.json')]
        if method == 'O02_alloc_q10':
            dataset52.main(['censor', 'run', '--', *args])
        else:
            need_force.main(['run', '--need', str(root/'need.json'), '--', *args])
    records(out, method, split)


def worker(root, job):
    # 每档独立进程，隔离仿真器和各方法在进程内安装的控制器。
    original = objects.mesh_path
    berry = original(BERRY, root/'assets')

    def mesh(oid, root=objects.ASSETS):
        return berry if oid == BERRY else original(oid, root)

    def require_local(ids):
        for oid in ids:
            if not mesh(oid).is_file():
                raise FileNotFoundError(mesh(oid))

    with (patch.object(objects, 'mesh_path', mesh), patch.object(objects, 'download', require_local),
          patch.object(harness, 'MAX_ATTEMPTS', 1)):
        if job == 'grades':
            grades(root)
        elif job == 'fit':
            fit(root)
        elif job in LEVELS:
            grasp(root, job, 'd52_train')
        else:
            method, split = job.split(':')
            grasp(root, method, split)


def stats(rows):
    counts = Counter(r['first'] for r in rows)
    n = len(rows)
    dropped = sum(counts[k] for k in phone15.LOST)
    missed = n - counts['held'] - counts['broke'] - dropped - counts['abort']
    fb = [r['attempts'][0].get('force_module', {}) for r in rows]
    return dict(n=n, held=counts['held'], broke=counts['broke'], dropped=dropped, missed=missed,
                abort=counts['abort'], held_pct=round(100*counts['held']/n, 3),
                broke_pct=round(100*counts['broke']/n, 3), dropped_pct=round(100*dropped/n, 3),
                missed_pct=round(100*missed/n, 3), over_cap=sum(v.get('over_cap', False) for v in fb),
                **{k: counts[k] for k in harness.OUTCOMES if k not in ('held', 'broke', 'abort')})


def report(root):
    catalog = read(dataset52.SPLIT_FILE)
    meta = {o['id']: o for group in ('train', 'test') for o in catalog[group]}
    runs = {m: [] for m in METHODS}
    for split in SEEDS:
        reference = None
        for method in METHODS:
            rows = records(root/'eval'/f'{method}_{split}', method, split)
            if reference is not None and signature(rows) != reference:
                raise ValueError(f'{split} 四组摆放或损伤阈值不同')
            reference = signature(rows)
            runs[method].extend(rows)
    groups = {**dataset52.split(), 'all': tuple(meta), **{oid: (oid,) for oid in meta}}
    lines = ['首次抓取，软体按刚体仿真，按力判损。', '分组 方法 回合 无损拿住 压坏 掉落 没抓到 中止 需求超过上限']
    table = []
    for group, ids in groups.items():
        item = meta.get(group, {})
        scores = {}
        for method in METHODS:
            s = stats([r for r in runs[method] if r['object'] in ids])
            scores[method] = s
            table.append(dict(group=group, name=item.get('name', ''), soft_as_rigid=item.get('deformable', ''),
                              method=method, **s))
            if group not in meta:
                rates = ' '.join(f"{s[k]}({s[k+'_pct']:.2f}%)" for k in ('held', 'broke', 'dropped', 'missed'))
                cap = s['over_cap'] if method.endswith('need_alloc') else '—'
                lines.append(f"{group} {method} {s['n']} {rates} {s['abort']} {cap}")
        if group not in meta:
            for base in METHODS[:-1]:
                delta = [100*(scores[METHODS[-1]][k]-scores[base][k])/s['n'] for k in ('held', 'broke')]
                lines.append(f'O02_need_alloc 相比 {base}，无损拿住 {delta[0]:+.2f}，压坏 {delta[1]:+.2f} 个百分点')
    with (root/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    (root/'summary.txt').write_text('\n'.join(lines)+'\n')
    print(*lines, sep='\n')


EVAL = tuple(f'{m}:{s}' for s in SEEDS for m in METHODS)


def run(root):
    prepare(root)
    logs = root/'logs'
    logs.mkdir(exist_ok=True)

    def launch(job):
        tag = job.replace(':', '_')
        done = logs/f'{tag}.done.txt'
        if done.exists():
            return True
        env = os.environ.copy()
        env.pop('FRONTEND_HOLDOUT', None)
        if job.endswith(':d52_test'):
            env['FRONTEND_HOLDOUT'] = '1'
        print('开始', job, flush=True)
        log = logs/f'{tag}.log'
        with log.open('a') as f:
            ret = subprocess.run([sys.executable, '-u', '-m', 'risk_mvp.frontend.censor_k',
                                  'worker', job, '--out', str(root)], env=env, stdout=f, stderr=subprocess.STDOUT)
        if ret.returncode:
            print('失败，查看', log, flush=True)
            return False
        done.write_text('ok\n')
        return True

    if not launch('grades'):
        sys.exit('新版草莓等级获取失败')
    failed = [name for name in LEVELS if not launch(name)]
    if failed:
        sys.exit(f'训练数据不全：{failed}')
    if not launch('fit'):
        sys.exit('训练或下限拟合失败')
    freeze(root/'frozen.json', {f: digest(root/f) for f in (
        'grades.json', 'translator/translator.pt', 'translator/belief.json', 'props/translator.json', 'need.json')})
    failed = [name for name in EVAL if not launch(name)]
    if failed:
        sys.exit(f'评价不全：{failed}')
    report(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('run', 'report', 'worker'):
        sub = commands.add_parser(command)
        sub.add_argument('--out', type=Path, default=OUT)
        if command == 'worker':
            sub.add_argument('job', choices=['grades', *LEVELS, 'fit', *EVAL])
    args = parser.parse_args()
    if args.command == 'worker':
        worker(args.out, args.job)
    elif args.command == 'report':
        report(args.out)
    else:
        run(args.out)
