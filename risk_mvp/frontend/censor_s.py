"""censor-S：保留 O 的五级判断和 P 的训练流程，增加接触材质和结构。"""
import argparse
import csv
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

from risk_mvp.astra_model import EFFORT, MODEL
from risk_mvp.frontend import censor_c as C, censor_k as K, censor_p as P, dataset52 as D
from risk_mvp.grasp.vlm_select import ask_json
from risk_mvp.vlm_query import codex_flags, preflight

OUT = Path('outputs/risk_mvp/censor_S')
OLD = Path('tmp-censor-P-results/censor_P')
VIEWS = P.GRADES.parent
MATERIALS = ('果蔬', '烘焙或脆片', '凝胶或凝乳', '纸或纸板', '塑料或橡胶',
             '金属', '玻璃或陶瓷', '木材', '织物', '其他或未知')
FLAGS = ('薄壁', '内部空腔', '内有填充物', '硬芯或支撑骨架', '多孔')
VALUES = {'是': 1, '否': -1, '未知': 0}
SCHEMA = dict(type='object', additionalProperties=False, required=['材质', *FLAGS],
              properties={'材质': dict(type='string', enum=list(MATERIALS)),
                          **{f: dict(type='string', enum=list(VALUES)) for f in FLAGS}})
PROMPT = """物体名称：{name}。重量：{grams} g。图片从左到右是同一物体的正视图、侧视图和俯视图。
请判断机器人从侧面夹持时，手指接触部位的主要材质和物体结构。结合图像、名称、重量和常识。
材质只选一个：""" + '、'.join(MATERIALS) + """。带包装的物体看包装外壳，忽略油漆和贴纸。
分别判断下列属性，每项独立回答“是”“否”或“未知”。证据不足就回答未知。
薄壁：接触处由较薄的壳或片构成。
内部空腔：内部有明显未填满的空间，不含微小气孔。
内有填充物：外壳或包装内有独立的内容物、填料或液体。
硬芯或支撑骨架：内部有比外层更硬、能承载压力的芯或骨架。
多孔：主体内部有大量细小孔隙。
仅返回 JSON，键为材质、薄壁、内部空腔、内有填充物、硬芯或支撑骨架、多孔。"""


def validate(attrs):
    if (set(attrs) != {'材质', *FLAGS} or attrs['材质'] not in MATERIALS
            or any(attrs[f] not in VALUES for f in FLAGS)):
        raise ValueError(f'材质或结构字段不符合定义：{attrs}')
    return attrs


def ask(out):
    P.require_5090()
    old = K.read(VIEWS/'inputs.json')
    items = old['objects']
    if set(items) != set(K.read(P.GRADES)) or len(items) != 52:
        raise ValueError('O 的物体清单不完整')
    hashes = {o: K.digest(VIEWS/'photos'/f'{o}.png') for o in items}
    if hashes != old['photos']:
        raise ValueError('三视图与 O 不一致')
    cache = out/'answers'
    cache.mkdir(exist_ok=True, parents=True)
    logs = out.parent/'censor_S_private'
    logs.mkdir(exist_ok=True)
    K.freeze(out/'inputs.json', dict(model=MODEL, effort=EFFORT, prompt=PROMPT,
                                    schema=SCHEMA, photos=hashes, objects=items))
    codex = shutil.which('codex') or 'codex'
    flags = codex_flags(codex)
    preflight(codex, flags, MODEL, EFFORT, log=logs/'preflight.log')
    answers = {}
    for oid, item in items.items():
        dest = cache/f'{oid}.json'
        if not dest.exists():
            raw = ask_json(codex, flags, VIEWS/'photos'/f'{oid}.png', PROMPT.format(**item),
                           SCHEMA, MODEL, EFFORT, 600, log=logs/f'{oid}.log')
            K.save(dest, validate(json.loads(raw[raw.find('{'):raw.rfind('}')+1])))
        answers[oid] = validate(K.read(dest))
        print(item['name'], answers[oid], flush=True)
    K.save(out/'attributes.json', answers)
    with (out/'attributes.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['object', '名称', '材质', *FLAGS])
        for o, v in answers.items():
            writer.writerow([o, items[o]['name'], v['材质'], *(v[key] for key in FLAGS)])


def encode(answers, train=None):
    # 只用训练物体决定哪些列有变化。常量列会使熟悉度计算除以极小的标准差。
    if train is None:
        train = D.split()['d52_train']
    columns = [*MATERIALS, *FLAGS]
    rows = {}
    for o, v in answers.items():
        validate(v)
        rows[o] = [int(v['材质'] == m) for m in MATERIALS] + [VALUES[v[f]] for f in FLAGS]
    keep = [i for i in range(len(columns)) if len({rows[o][i] for o in train}) > 1]
    if not keep:
        raise ValueError('训练物体没有可区分的属性')
    return dict(columns=[columns[i] for i in keep],
                values={o: [r[i] for i in keep] for o, r in rows.items()})


def card_builder(semantics):
    original = C.card

    def card(oid, grade, mass_kg, extent_m):
        base = original(oid, grade, mass_kg, extent_m)
        extra = np.asarray(semantics['values'][oid], dtype=np.float32)[None, :]
        # 最后五列预留给历史摘要，PriorNet 会将它们清零。
        cut = base.shape[1] - P.CB.SUMMARY_DIM
        return np.concatenate((base[:, :cut], extra, base[:, cut:]), axis=1)
    return card


def train(out):
    P.require_5090()
    if (out/'translator.pt').exists():
        raise SystemExit('已有模型。仅汇总请使用 report。')
    answers = K.read(out/'attributes.json')
    grades = K.read(P.GRADES)
    if set(answers) != set(grades) or len(grades) != 52:
        raise ValueError('属性和五级判断必须逐件对应')
    if K.read(OLD/'settings.json')['grades_sha256'] != K.digest(P.GRADES):
        raise ValueError('五级判断与 P 不同')
    for oid in answers:
        if answers[oid] != K.read(out/'answers'/f'{oid}.json'):
            raise ValueError(f'{oid} 属性与原回答不一致')
    semantics = encode(answers)
    K.freeze(out/'encoding.json', semantics)
    with patch.object(C, 'card', card_builder(semantics)):
        P.train(out, extra=dict(features=OLD/'features.json', semantic_inputs=semantics))
    report(out)


def report(out):
    P.report(out, baseline_p=K.read(OLD/'belief.json'))
    with (out/'comparison.csv').open(encoding='utf-8-sig') as stream:
        test = [r for r in csv.DictReader(stream) if r['split'] == 'd52_test']
    lines = []
    for metric in ('median', 'q20'):
        delta = [float(r['S_'+metric+'_logerr']) - float(r['P_'+metric+'_logerr']) for r in test]
        lines.append(f'留出 {metric}：误差降低 {sum(x<0 for x in delta)} 件，增加 {sum(x>0 for x in delta)} 件')
    with (out/'summary.txt').open('a') as f:
        f.write('\n'.join(lines)+'\n')
    print(*lines, sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('ask', 'train', 'report'))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    {'ask': ask, 'train': train, 'report': report}[args.stage](args.out)
