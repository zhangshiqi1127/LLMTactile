"""复核五级特征、训练数据隔离和配对指标，不重训。"""
import csv
import math

import numpy as np
import pytest

from risk_mvp.frontend import censor_p as P


@pytest.mark.parametrize('name', [None, 'NVIDIA GeForce RTX 4090', 'NVIDIA GeForce RTX 5090 Laptop GPU'])
def test_no_fallback(name, monkeypatch, tmp_path):
    monkeypatch.setattr(P.torch.cuda, 'is_available', lambda: name is not None)
    monkeypatch.setattr(P.torch.cuda, 'get_device_name', lambda i: name)
    monkeypatch.setattr(P, 'inputs', lambda: pytest.fail('不应读取训练数据'))
    with pytest.raises(SystemExit, match='5090'):
        P.train(tmp_path)
    assert not list(tmp_path.iterdir())


def test_5090(monkeypatch):
    monkeypatch.setattr(P.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(P.torch.cuda, 'get_device_name', lambda i: 'NVIDIA GeForce RTX 5090')
    selected = []
    monkeypatch.setattr(P.torch.cuda, 'set_device', selected.append)
    assert P.require_5090() == 'NVIDIA GeForce RTX 5090'
    assert selected == [0]


def test_archive_and_features(monkeypatch):
    # 仅检查数据编码，不拟合、不训练。
    grades = P.K.read(P.GRADES)
    info = {o: dict(mass_kg=e['mass_g']/1000, extent_m=np.asarray(e['bbox_mm'])/1000)
            for o, e in P.D.all_objects().items()}
    monkeypatch.setattr(P.C, 'group_prior', lambda inst, source: {'all': {'source':source}})
    old_levels = P.C.GRADES
    samples, prior = P.training_data(grades, info)
    assert len(samples) == 6293
    assert prior['all']['source'] == 'outcomes'
    assert P.C.GRADES == old_levels
    train = {s['obj']['oid'] for s in samples}
    assert len(train) == 33 and train.isdisjoint(P.D.split()['d52_test'])
    assert set(grades) == set(info) == set(P.D.all_objects())
    assert info['ph_strawberry']['mass_kg'] == pytest.approx(.02175)
    assert info['ph_strawberry']['extent_m'] == pytest.approx([.04, .032, .033])
    cards = {s['obj']['oid']:s['cards'][0] for s in samples}
    assert {grades[o]['grade'] for o in cards} == set(range(1, 6))
    for o, card in cards.items():
        assert len(card) == 10+P.CB.SUMMARY_DIM
        assert np.array_equal(card[:5], np.eye(5)[grades[o]['grade']-1])
        assert card[5] == pytest.approx(grades[o]['confidence'])
        assert math.exp(card[6]) == pytest.approx(info[o]['mass_kg'])
        assert np.allclose(np.exp(card[7:10]), sorted(info[o]['extent_m'], reverse=True))
        assert not card[10:].any()


def test_quantile_and_report(tmp_path):
    old = P.K.read(P.BASE/'translator/belief.json')
    med, low = P.predicted(old['ds_ext_003_corn'])
    assert med == 3.8784 and low == pytest.approx(2.248, abs=.001)
    P.K.save(tmp_path/'belief.json', old)
    P.report(tmp_path)
    with (tmp_path/'comparison.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 52
    assert sum(r['split'] == 'd52_test' for r in rows) == 19
    assert all(r['P_cap'] == r['K_cap'] and float(r['P_cap']) <= 25 for r in rows)
    box = next(r for r in rows if r['object'] == 'ds_new_18')
    assert float(box['reference_q20']) == pytest.approx(8*(35/8)**.2)
