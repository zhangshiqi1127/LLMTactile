"""need_force.py: the needed force from held / dropped levels, and as the allocator's lower bound (no simulator)."""
import json

import numpy as np
import pytest

from risk_mvp.frontend import need_force as N, slip_reflex as S

LEVELS = (.25, .5, 1., 2., 4., 8., 16., 32.)
MASS = dict(a=.05, b=.1, c=.2, d=.3)


def _outcome(level, need, breaks):
    return 'broke' if level > breaks else 'held' if level >= need else 'lost_lift'


def _runs(tmp_path, k=2., breaks=20., fingers=3):
    """Objects that hold from k m g / MU_NOM on and break above `breaks`."""
    press = ['thumb', 'index', 'middle'][:fingers]
    for level in LEVELS:
        recs = [dict(object=o, layout=i, final=_outcome(level, k*m*N.G/N.MU_NOM, breaks),
                     attempts=[dict(plan=dict(press=press))]) for o, m in MASS.items() for i in range(4)]
        d = tmp_path/f'L{level}'
        d.mkdir()
        (d/'results.json').write_text(json.dumps(dict(records=recs)))
        (d/'level.json').write_text(json.dumps(dict(level=level)))
    return {o: dict(mass_kg=m, safe_force_N=[breaks, breaks], sigma_log=.2) for o, m in MASS.items()}


def test_needed_level():
    d, h, b = 'dropped', 'held', 'broke'
    assert N.needed({1.: d, 2.: h, 4.: h}) == 2. and N.needed({4.: b, 2.: h, 1.: d}) == 2.
    assert N.needed({1.: h, 2.: h}) is None                       # holds at the lowest level: only an upper bound
    assert N.needed({1.: d, 2.: d, 4.: b}) is None                # no level holds: the grasp, not the force
    assert N.needed({1.: b, 2.: h}) is None


def test_rates_at_interpolates():
    lays = {0: {1.: 'dropped', 4.: 'held'}, 1: {1.: 'dropped', 4.: 'broke'}}
    assert N.rates_at(lays, 1.) == (0., 0.) and N.rates_at(lays, 100.) == (.5, .5)
    assert N.rates_at(lays, 2.) == (pytest.approx(.25), pytest.approx(.25))


def test_objects_weigh_the_same():
    ratios = dict(a=[1.]*100, b=[2.], c=[3.])
    assert N.quantile(ratios, .5, ratios) == 2. and N.quantile(ratios, .3, ratios) == 1.
    assert N.factor(ratios, dict(a=2, b=3, c=3), .5, 3, leave='a') == 2.


def test_fit_finds_a_force_that_holds(tmp_path):
    props = _runs(tmp_path)
    r = N.fit(N.load_levels(tmp_path), props)
    assert 2. <= r['k']['3'] <= 4.                                # the next level is at most twice the true need
    best = next(t for t in r['leave_one_out'] if t['quantile'] == r['quantile'])
    assert best['broke'] == 0. and best['held'] >= max(t['held']-t['broke'] for t in r['leave_one_out'])-1e-9
    assert r['objects']['a'] == dict(fingers=3, n_need=4, never_held=0, median_ratio=r['objects']['a']['median_ratio'])


class _Scene:
    E = 2

    def object_pose(self):
        return np.zeros((2, 3)), np.tile(np.eye(3), (2, 1, 1))


@pytest.mark.parametrize('mass, over', [(.1, False), (5., True)])
def test_lower_bound_is_the_need_and_never_above_the_cap(mass, over):
    fingers = ('thumb', 'index', 'middle')
    props = dict(safe_force_N=[10., 10.], sigma_log=.5)
    need = dict(k={'2': 5., '3': 3.}, quantile=.8)
    tg = {f: np.full(2, 2. if f == 'thumb' else 1.) for f in fingers}
    lp = N.need_loop(need)(_Scene(), fingers, tg, mass, S.object_hazard([10, 10], sigma=.5), slip=False,
                           q='moduleB_fb_q', props=props)
    cap = S.belief_quantile([10, 10], .5, S.Q_CAP)
    want = min(3*mass*N.G/N.MU_NOM, cap)
    assert lp.q_hi == pytest.approx(cap) and lp.q_lo == pytest.approx(want)
    assert np.allclose(tg['thumb'], want) and np.allclose(tg['index'], want/2) and np.allclose(lp.start[:, 0], want)
    assert lp.summary(0)['over_cap'] is over


def test_fixed_hold_uses_the_estimates_only():
    from risk_mvp.frontend import censor_c as C
    need = dict(k={'2': 5., '3': 3.}, quantile=.8)
    props = dict(x=dict(mass_kg=.1, safe_force_N=[10., 10.], sigma_log=.5))
    old, C.CURRENT['oid'] = C.CURRENT['oid'], 'x'
    try:
        hold = N.fixed_hold(need, props)
        a = hold(dict(thumb=2., index=1., middle=1.), 'tripod', .5, .6)
        assert a == hold(dict(thumb=2., index=1., middle=1.), 'tripod', 9., 1.)       # not the true mass, friction
        assert a['thumb'] == pytest.approx(3*.1*N.G/N.MU_NOM, abs=1e-3) and a['index'] < a['thumb']
        assert hold(dict(thumb=1., index=1.), 'pinch', .5, .6)['thumb'] == pytest.approx(5*.1*N.G/N.MU_NOM, abs=1e-3)
    finally:
        C.CURRENT['oid'] = old
