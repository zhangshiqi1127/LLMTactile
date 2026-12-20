"""censor_c.py (task censor-C): Astra grade parsing, censored rows, the translator's samples and training."""
import json

import numpy as np
import pytest


def test_parse_grade():
    from risk_mvp.frontend import censor_c as C
    g = C.parse('x {"name": "apple", "material": "fruit", "grade": "normal", "confidence": 0.8} y')
    assert g == dict(name='apple', material='fruit', grade='normal', confidence=.8)
    with pytest.raises(ValueError):
        C.parse('{"name": "a", "material": "b", "grade": "soft", "confidence": 0.5}')


def test_grasp_rows_broke_and_survived():
    from risk_mvp.frontend import censor_c as C
    att = dict(broke=True, max_finger_N=dict(thumb=3., index=1.2, middle=.01),
               damage_event=dict(region=0, lower_N=2.5, sustained_N=3.1))
    rows = C.grasp_rows(att)
    assert rows == [dict(region=0, broke=True, lower=2.5, upper=3.1, finger='thumb'),
                    dict(region=0, broke=False, lower=1.2, upper=None, finger='index')]
    assert all(not r['broke'] for r in C.grasp_rows(dict(broke=False, max_finger_N=dict(thumb=1., index=.5))))


def test_sustained_judge_and_fixed_hold():
    from risk_mvp import damage as D
    from risk_mvp.frontend import censor_c as C
    C.install_sustained()
    j = D.DamageJudge(np.full((1, 2), 10.))
    for t, f in enumerate([1., 9., 1., 1., 1.]):          # a one-tick spike is not sustained
        j.update(np.array([[f, .5]]), t)
    assert np.allclose(j.max_raw, j.max_sustained) and j.max_raw[0, 0] == pytest.approx(1.)
    hold = C.fixed_hold(4.)
    out = hold(dict(thumb=2., index=1., middle=1.), 'tripod', .2, .8)
    assert out['thumb'] == pytest.approx(4.) and all(v > 0 for v in out.values())


def _fake_runs(tmp_path, rng):
    thr = {('ph_a', i): float(np.exp(rng.uniform(np.log(.5), np.log(3)))) for i in range(6)}
    thr.update({('ph_b', i): float(np.exp(rng.uniform(np.log(10), np.log(40)))) for i in range(6)})
    for level in (.5, 2., 8., 32.):
        recs = []
        for (o, i), t in thr.items():
            broke = level > t
            att = dict(outcome='broke' if broke else 'held', threshold_N=t, broke=broke,
                       max_finger_N=dict(thumb=min(level, t*1.2), index=level/2),
                       damage_event=dict(region=0, lower_N=t*.9, sustained_N=t*1.1) if broke else None)
            recs.append(dict(object=o, layout=i, attempts=[att]))
        d = tmp_path/f'L{level}'
        d.mkdir()
        (d/'results.json').write_text(json.dumps(dict(records=recs)))
        (d/'level.json').write_text(json.dumps(dict(level=level)))
    return thr


def test_translator_learns_the_grade(tmp_path):
    from risk_mvp.frontend import censor_c as C
    from risk_mvp import censor_bayes as CB
    rng = np.random.default_rng(0)
    thr = _fake_runs(tmp_path, rng)
    inst = C.load_data(sorted(tmp_path.iterdir()))
    assert len(inst) == len(thr) and all(len(e['grasps']) == 4 for e in inst.values())
    grades = dict(ph_a=dict(grade='fragile', confidence=.9), ph_b=dict(grade='strong', confidence=.9))
    info = dict(ph_a=dict(mass_kg=.01, extent_m=[.05, .04, .01]), ph_b=dict(mass_kg=.1, extent_m=[.2, .05, .03]))
    s = C.samples_from(inst, grades, info)
    assert s and s[0]['cards'].shape[0] == 1 and s[0]['pool_rows']
    gp = C.group_prior(inst)
    ens = CB.train(s, gp, members=1, steps=300, seed=0)
    b = C.belief(ens, grades, info)
    assert b['ph_a']['median_N'] < b['ph_b']['median_N']
    assert all(np.isfinite(v['sigma_log']) and v['sigma_log'] > 0 for v in b.values())
