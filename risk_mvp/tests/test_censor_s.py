"""离线验证输入、列位置和报表。无模型服务、训练和仿真。"""
import csv
import json

import numpy as np
import pytest

from risk_mvp.frontend import censor_s as S


def attributes(i):
    return {'材质': S.MATERIALS[i % 2], **{k: ('是' if i % 3 else '否') for k in S.FLAGS}}


def test_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(S.P.torch.cuda, 'is_available', lambda: False)
    for action in (S.ask, S.train):
        with pytest.raises(SystemExit, match='5090'):
            action(tmp_path)
    assert not list(tmp_path.iterdir())


def test_train_only_and_reserved_columns(monkeypatch):
    split = S.D.split()
    data = {o:attributes(i) for i,o in enumerate(split['d52_train']+split['d52_test'])}
    oid = split['d52_test'][0]
    data[oid].update(材质='木材', 多孔='未知')
    encoding = S.encode(data)
    assert '木材' not in encoding['columns']
    assert encoding['values'][oid][-1] == 0
    monkeypatch.setattr(S.C, 'GRADES', S.P.LEVELS)
    grade = S.K.read(S.P.GRADES)[oid]
    inputs = (oid, grade, .1, [.04, .06, .03])
    before = S.C.card(*inputs)
    after = S.card_builder(encoding)(*inputs)
    assert np.array_equal(before[:, :10],after[:, :10])
    assert np.array_equal(after[0, 10:-5], encoding['values'][oid])
    assert not after[:, -5:].any()
    assert np.array_equal(S.P.CB.prior_cards(dict(cards=after)), after)


def test_no_grade_or_damage_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(S.P, 'require_5090', lambda: 'test')
    monkeypatch.setattr(S, 'preflight', lambda *args, **kw: None)
    monkeypatch.setattr(S, 'codex_flags', lambda c: set())
    calls = []
    out = tmp_path/'S'
    items = S.K.read(S.VIEWS/'inputs.json')['objects']

    def fake(codex, flags, photo, text, schema, *args, **kw):
        assert text == S.PROMPT.format(**items[photo.stem])
        assert '阈值' not in text and '易碎' not in text and 'grade' not in schema['properties']
        calls.append(photo.stem)
        return json.dumps(attributes(len(calls)))
    monkeypatch.setattr(S, 'ask_json', fake)
    S.ask(out)
    S.ask(out)
    assert len(set(calls)) == len(calls) == 52
    assert len(S.K.read(out/'attributes.json')) == 52
    with pytest.raises(ValueError):
        S.validate(dict(attributes(1), grade=3))


def test_same_predictions_report(tmp_path):
    S.K.save(tmp_path/'belief.json', S.K.read(S.OLD/'belief.json'))
    S.report(tmp_path)
    with (tmp_path/'comparison.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 52
    assert all(r['P_q20'] == r['S_q20'] for r in rows)
    assert 'd52_test S 19 1.628 1.667 14' in (tmp_path/'summary.txt').read_text()
