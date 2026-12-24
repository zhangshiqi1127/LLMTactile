"""pose_select.py and grasp_need.py without the simulator."""
import json

import numpy as np
import pytest

from risk_mvp.frontend import api, grasp_need as N, pose_select as S


def touch(*rows):
    return {f: dict(point=p, normal_in=n) for f, p, n in rows}


PINCH = touch(('thumb', [-.03, 0, 0], [1, 0, 0]), ('index', [.03, 0, 0], [-1, 0, 0]))


# ---------------------------------------------------------------- needed force
def test_opposed_pinch_through_the_centre():
    assert N.grasp_need(PINCH, [0, 0, 0], mu=.5) == pytest.approx(1., abs=1e-3)          # 2 mu F = weight
    assert N.grasp_need(PINCH, [0, 0, 0], mu=1.) == pytest.approx(.5, abs=1e-3)


def test_centre_beside_the_contact_line_needs_torsion():
    # torque = weight x 1 cm = 2 mu r F
    assert N.grasp_need(PINCH, [0, .01, 0], mu=.5, patch_m=.005) == pytest.approx(2., abs=1e-3)
    assert N.grasp_need(PINCH, [0, .01, 0], mu=.5, patch_m=0.) == float('inf')


def test_three_fingers_the_largest_counts():
    t = touch(('thumb', [-.03, 0, 0], [1, 0, 0]), ('index', [.03, .02, 0], [-1, 0, 0]),
              ('middle', [.03, -.02, 0], [-1, 0, 0]))
    assert N.grasp_need(t, [0, 0, 0], mu=.5) == pytest.approx(1., abs=1e-3)              # the thumb


def test_no_balance():
    down = touch(('thumb', [-.01, 0, .02], [0, 0, -1]), ('index', [.01, 0, .02], [0, 0, -1]))
    assert N.grasp_need(down, [0, 0, 0]) == float('inf')
    assert N.grasp_need(dict(list(PINCH.items())[:1]), [0, 0, 0]) == float('inf')


def test_centroid_of_a_box_with_uneven_points():
    corners = np.array([[x, y, z] for x in (0, 2) for y in (0, 4) for z in (0, 6)], float)
    extra = np.array([[.1, .1, .1], [.2, .1, .1], [.1, .2, .3]])
    assert np.allclose(N.centroid(np.r_[corners, extra]), [1, 2, 3])


# ---------------------------------------------------------------- force
def test_tight_forces():
    f = S.tight_forces(dict(thumb=2., index=1., middle=1.), 'tripod', .2, .8, 4)
    assert f['thumb'] == pytest.approx(4*.2*9.81/1.6, abs=1e-3)
    assert f['index'] == pytest.approx(f['thumb']/2, abs=1e-3) == f['middle']
    light = S.tight_forces(dict(thumb=4., index=4.), 'pinch', .0019, .8, 8)              # the plan's force is ignored
    assert light == dict(thumb=S.FORCE_MIN_N, index=S.FORCE_MIN_N)


# ---------------------------------------------------------------- picking
def plan(x=0., finger_set='pinch'):
    return dict(finger_set=finger_set, offset=[x, 0, .1], quat=[1, 0, 0, 0])


class Policy:
    def candidates(self, obs):
        return [(plan(.00), 3.), (plan(.02), 1.), (plan(.04), float('inf')), (plan(.06), 2.)]

    def plan(self, obs):
        return self.candidates(obs)[1][0]

    def retry(self, obs, report):
        return plan()


def obs(i=0):
    return dict(center=np.array([.1*i, 0, 0]), points=np.zeros((4, 3)), height=.05, attempt=0)


def test_picker():
    assert S.Picker(Policy(), 'best').plan(obs())['offset'][0] == .02
    p = S.Picker(Policy(), '3')
    assert p.plan(obs())['offset'][0] == .06 and p.retry(obs(), {}) is None
    assert p.log == [dict(index=3, needs=[3., 1., None, 2.])]
    q = S.Picker(Policy(), '7')
    with pytest.raises(IndexError):
        q.plan(obs())
    assert q.log[0]['index'] is None                       # the log keeps its place
    a = [S.Picker(Policy(), 'random').plan(obs(i))['offset'][0] for i in range(40)]
    assert a == [S.Picker(Policy(), 'random').plan(obs(i))['offset'][0] for i in range(40)] and len(set(a)) == 4


def test_distinct():
    v = [api.validate(plan(x))[0] for x in (0., .005, .02)]
    assert S.n_distinct(v) == 2 and S.same_plan(v[0], v[0]) and not S.same_plan(v[0], v[1])
    assert S.different(v[0], api.validate(plan(0., 'tripod'))[0])


# ---------------------------------------------------------------- ranking and comparison
def sweeps(first):
    """first[i][j][k]: outcome of candidate i on layout j at force k."""
    needs = [1., 2.]
    return [{k: ([dict(object='a', layout=j, first=first[i][j][k]) for j in range(len(first[i]))],
                 [dict(index=i, needs=needs) for _ in first[i]]) for k in S.KS} for i in range(2)]


def test_rank():
    h, d = 'held', 'lost_lift'
    good, bad = {2: h, 4: h, 8: h}, {2: d, 4: d, 8: h}
    s = S.rank_stats(S.rank_rows(sweeps([[good, good, bad], [bad, bad, good]])))['all']
    assert s['pairs'] == 3 and s['agree'] == pytest.approx(2/3)
    assert s['best'] == pytest.approx(7/9) and s['random'] == pytest.approx(2/3) and s['possible'] == 1.


def write_sweep(d, rate, md5='x'):
    for k in S.KS:
        (d/f'k{k}').mkdir(parents=True)
        recs = [dict(object=o, layout=j, first='held' if j < rate*4 else 'lost_lift', final='held')
                for o in 'ab' for j in range(4)]
        (d/f'k{k}'/'results.json').write_text(json.dumps(dict(split='d52_test', seed=1, layouts_per_object=4,
                                                              records=recs)))


def test_compare(tmp_path):
    write_sweep(tmp_path/'old', .25)
    write_sweep(tmp_path/'new', .75)
    S.main(['compare', '--runs', f'old={tmp_path/"old"}', f'new={tmp_path/"new"}', '--out', str(tmp_path/'c')])
    r = json.loads((tmp_path/'c'/'compare.json').read_text())['runs']
    assert r['new']['minus_first']['points'] == pytest.approx(50.) and r['old']['mean'] == pytest.approx(.25)
    assert r['new']['mean_with_retries'] == 1.


def test_force_flags_are_refused():
    with pytest.raises(SystemExit):
        S.main(['dev', '--', 'run', '--damage', '--out', 'x'])
    with pytest.raises(SystemExit):
        S.main(['sweep', '--', '--policy', 'p.py', '--hold-k', '2', '--out', 'x'])
