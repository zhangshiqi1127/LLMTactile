"""censor-P：复用 K 的抓取记录，使用 O 的五级输入重训损伤先验。"""
import argparse
import csv
import math
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from risk_mvp import censor_bayes as CB, objects
from risk_mvp.frontend import censor_c as C, censor_k as K, dataset52 as D

BASE = Path('tmp-censor-K-results/censor_K')
GRADES = Path('tmp-censor-O-results/censor_O/grades5.json')
OUT = Path('outputs/risk_mvp/censor_P')
LEVELS = (1, 2, 3, 4, 5)
STEPS = 3000
MEMBERS = 5


def require_5090():
    if not torch.cuda.is_available():
        raise SystemExit('需要 RTX 5090，未发现 CUDA，已停止。')
    name = torch.cuda.get_device_name(0)
    if not re.search(r'\bRTX 5090\b', name, re.I) or 'laptop' in name.lower():
        raise SystemExit(f'CUDA:0 为 {name}，需要 RTX 5090，已停止。')
    torch.cuda.set_device(0)
    return name


def inputs():
    grades = K.read(GRADES)
    objs = D.all_objects()
    if set(grades) != set(objs) or len(grades) != 52:
        raise ValueError('五级判断与 52 件清单不一致')
    for g in grades.values():
        if type(g['grade']) is not int or g['grade'] not in LEVELS or not 0 <= g['confidence'] <= 1:
            raise ValueError(g)
    # 与 K 使用完全相同的 OBJ 和质量。N 只更新了视觉输入。
    hashes = K.read(BASE/'inputs.json')
    old_props = K.read(BASE/'props/translator.json')
    original = objects.mesh_path
    berry = original(K.BERRY, K.OUT/'assets')

    def mesh(oid, root=objects.ASSETS):
        return berry if oid == K.BERRY else original(oid, root)

    for o in objs:
        if K.digest(mesh(o)) != hashes[o]:
            raise ValueError(f'{o} 的网格与 K 不一致')
    D.install()
    with patch.object(objects, 'mesh_path', mesh):
        info = C.object_info(sorted(grades))
    for o, v in info.items():
        if not math.isclose(v['mass_kg'], old_props[o]['mass_kg']):
            raise ValueError(f'{o} 质量与 K 不一致')
    return grades, info


def training_data(grades, info):
    dirs = sorted(BASE/'data'/name for name in K.LEVELS)
    ref = None
    for path in dirs:
        sig = K.signature(K.records(path, path.name, 'd52_train'))
        if ref is not None and sig != ref:
            raise ValueError('八档摆放不一致')
        ref = sig
    inst = C.load_data(dirs)
    with patch.object(C, 'GRADES', LEVELS):
        samples = C.samples_from(inst, grades, info)
    if len(samples) != 6293 or {s['obj']['oid'] for s in samples} != set(D.split()['d52_train']):
        raise ValueError('有效样本数或训练物体不匹配')
    return samples, C.group_prior(inst, 'outcomes')


def train(out, *, extra=None):
    gpu = require_5090()
    print('CUDA:0', gpu, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    if extra is None:
        grades, info = inputs()
    else:
        grades, info = K.read(GRADES), K.read(extra['features'])
    samples, prior = training_data(grades, info)
    dim = samples[0]['cards'].shape[-1]
    print(len(samples), 'samples', dim, 'features', prior, flush=True)
    K.save(out/'features.json', info)
    K.save(out/'settings.json', dict(members=MEMBERS, steps=STEPS, seeds=list(range(MEMBERS)),
                                    device='cuda:0', gpu=gpu,
                                    samples=len(samples), grades_sha256=K.digest(GRADES), prior=prior))
    ens = CB.train(samples, prior, members=MEMBERS, steps=STEPS, seed=0, device='cuda:0', log=print)
    if not all(next(net.parameters()).is_cuda for net in ens.nets):
        raise RuntimeError('训练设备错误')
    # 训练结束后才转为便于加载的权重格式。
    ens.device = 'cpu'
    ens.nets = [net.cpu() for net in ens.nets]
    torch.save(dict(ensemble=ens, group_prior=prior, grades=grades, objects=sorted(D.split()['d52_train']),
                    grade_order=LEVELS, **({'semantic_inputs': extra['semantic_inputs']} if extra else {})), out/'translator.pt')
    with patch.object(C, 'GRADES', LEVELS):
        predictions = C.belief(ens, grades, info)
    K.save(out/'belief.json', predictions)
    props = {o: dict(mass_kg=info[o]['mass_kg'], safe_force_N=[v['median_N']]*2,
                     sigma_log=v['sigma_log'], source='translator', trust=v['trust']) for o,v in predictions.items()}
    K.save(out/'translator.json', props)
    if extra is None:
        report(out)


def predicted(v):
    from statistics import NormalDist
    med = v['median_N']
    return med, med*math.exp(NormalDist().inv_cdf(.2)*v['sigma_log'])


def report(out, *, baseline_p=None):
    # 只有完成训练、写出预测后才在这里读取 K 评价时的阈值区间。
    old, new = K.read(BASE/'translator/belief.json'), K.read(out/'belief.json')
    models = {'K':old, 'P':new} if baseline_p is None else {'P':baseline_p, 'S':new}
    grades, objs = K.read(GRADES), D.all_objects()
    rows = []
    for split, ids in D.split().items():
        for oid in ids:
            lo, hi = old[oid]['dataset_range_N']
            truth = math.sqrt(lo*hi)
            q20 = lo*(hi/lo)**.2
            row = dict(split=split, object=oid, name=objs[oid]['name'], grade=grades[oid]['grade'],
                       reference_median=truth, reference_q20=q20)
            for tag, model in models.items():
                median, q = predicted(model[oid])
                row.update({tag+'_median':median, tag+'_q20':q, tag+'_cap':min(25., q),
                            tag+'_median_logerr':abs(math.log(median/truth)),
                            tag+'_q20_logerr':abs(math.log(q/q20)),
                            tag+'_within2':int(.5 <= median/truth <= 2)})
            rows.append(row)
    with (out/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = ['分组 方法 件数 中位预测平均倍数误差 20%分位平均倍数误差 中位预测在两倍内的件数（倍数为几何平均）']
    for split in (*D.split(), 'all'):
        group = [r for r in rows if split == 'all' or r['split'] == split]
        for tag in models:
            errors = [math.exp(np.mean([r[tag+'_'+m+'_logerr'] for r in group])) for m in ('median','q20')]
            good = sum(r[tag+'_within2'] for r in group)
            lines.append(f'{split} {tag} {len(group)} {errors[0]:.3f} {errors[1]:.3f} {good}')
    print(*lines, sep='\n')
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train','report'))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == 'train':
        if (args.out/'translator.pt').exists():
            parser.error('已有模型，不覆盖。只看结果请用 report。')
        train(args.out)
    else:
        report(args.out)
