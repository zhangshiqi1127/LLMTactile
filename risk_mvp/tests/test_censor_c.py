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
            # Stop both fingers at the first break. Otherwise the index reports
            # survival above the same object's already observed breaking force.
            peak = min(level, t*1.1)
            att = dict(outcome='broke' if broke else 'held', threshold_N=t, broke=broke,
                       max_finger_N=dict(thumb=peak, index=peak/2),
                       damage_event=dict(region=0, lower_N=t*.9, sustained_N=peak) if broke else None)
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


def test_belief_force_and_slip_tighten():
    """censor-F: thumb fixed at the belief's 10 % quantile; slip > X mm of the touched points in the wrist frame
    tightens every pressing finger x SLIP_STEP, at most to the cap, once per X mm, after the cooldown."""
    import numpy as np
    from risk_mvp.frontend import censor_c as C
    f = C.belief_force({'a': dict(safe_force_N=[10., 10.], sigma_log=.5), 'b': dict(safe_force_N=[100., 100.])}, .1)
    assert abs(f['a']-10*np.exp(.5*-1.2816)) < 1e-3 and f['b'] == C.FMAX_N

    class Sc:
        E = 1

        def __init__(self):
            self.obj = np.zeros(3)

        def object_pose(self):
            return self.obj[None].copy(), np.eye(3)[None]

        def wrist_pose(self):
            return np.zeros((1, 3)), np.array([[1., 0, 0, 0]])
    sc = Sc()
    tg = dict(thumb=np.array([2.]), index=np.array([1.]))
    st = C.SlipTighten(sc, ('thumb', 'index'), tg, cap_thumb=2.5, mm=2., cooldown=1)
    c = {g: dict(point=np.array([[.01, 0, 0]]), has=np.array([True])) for g in ('thumb', 'index')}
    st.update(c, 'close')
    assert st.anchor[0] is None
    st.update(c, 'lift')                                  # reference
    sc.obj = np.array([0, 0, -.0015])                     # 1.5 mm: nothing
    st.update(c, 'lift')
    assert tg['thumb'][0] == 2.
    sc.obj = np.array([0, 0, -.0025])                     # 2.5 mm: tighten x 1.1, both fingers
    st.update(c, 'hold')
    assert abs(tg['thumb'][0]-2.2) < 1e-9 and abs(tg['index'][0]-1.1) < 1e-9
    sc.obj = np.array([0, 0, -.004])                      # 1.5 mm more since the new reference: nothing
    st.update(c, 'hold')
    assert abs(tg['thumb'][0]-2.2) < 1e-9
    sc.obj = np.array([0, 0, -.007])                      # 3 mm more: tighten again, 2.42 N
    st.update(c, 'hold')
    assert abs(tg['thumb'][0]-2.42) < 1e-9
    sc.obj = np.array([0, 0, -.010])                      # again: capped at 2.5 N
    st.update(c, 'hold')
    assert abs(tg['thumb'][0]-2.5) < 1e-9
    sc.obj = np.array([0, 0, -.013])                      # at the cap: no more
    st.update(c, 'hold')
    s = st.summary(0)
    assert s['tightens'] == 3 and abs(s['slip_max_mm']-13.) < 1e-6 and s['mode'] == 'belief_slip'


def test_prior_from_outcomes_only():
    """The default prior never reads the hidden thresholds, and still lands near their centre and spread."""
    from risk_mvp.frontend import censor_c as C
    thr = np.exp(np.random.default_rng(1).normal(np.log(6.), .9, 200))
    inst = {}
    for i, t in enumerate(thr):
        gr = [dict(rows=[dict(region=0, broke=lv > t, lower=(t*.9 if lv > t else lv),
                              upper=(t*1.1 if lv > t else None))]) for lv in C.LEVELS]
        inst['o', i] = dict(threshold_N=float(t), grasps=gr)
    g = C.group_prior(inst)['all']
    assert g['source'] == 'outcomes'
    assert abs(np.log(g['median_N'])-np.log(thr).mean()) < .15 and abs(g['sigma_obj']-np.log(thr).std()) < .15
    for e in inst.values():
        del e['threshold_N']
    assert C.group_prior(inst)['all'] == g
    with pytest.raises(ValueError):
        C.group_prior(inst, 'other')
