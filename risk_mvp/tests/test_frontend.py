"""Frontend experiment (risk_mvp/frontend): observation, plan limits, attempts and retries, stages, compare.
No Genesis: the simulator is replaced by a fake runner."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risk_mvp.frontend import api, harness as H  # noqa: E402
from risk_mvp.grasp import library as L  # noqa: E402

CUBE = np.array([[x, y, z] for x in (-.02, .02) for y in (-.03, .03) for z in (-.04, .04)])


def row(**kw):
    r = dict(success=False, pre_touch=False, lift_m=.05, drift_mm=1., rot_deg=1., hold_contact_frac=dict(thumb=1.,
             index=1., middle=1.), first_loss=(None, None), ik_err_pre=0., ik_err_align=0., table_N_before_close=0.,
             approach_shift_mm=0., close_shift_mm=0., all_touch_s=.5)
    r.update(kw)
    return r


class FakeRunner:
    """Outcome decided by the plan: tilt sign of the quaternion's x part and finger set (for tests)."""

    def __init__(self, lays, decide):
        self.hull = CUBE
        self.lays = lays
        self.centers = np.array([[.5, 0, .1]]*len(lays))
        self.decide = decide
        self.calls = []

    def run(self, plans):
        self.calls.append(sorted(plans))
        return {e: self.decide(e, p) for e, p in plans.items()}


def test_observe_noise_and_no_identity():
    rng = np.random.default_rng(0)
    obs = api.observe(np.array([.5, 0, .1]), CUBE, rng)
    assert set(obs) == {'center', 'points', 'height', 'attempt'}
    assert np.linalg.norm(obs['center']-[.5, 0, .1]) < .02
    # points are relative to the measured centre: centre error + point noise only
    assert np.abs(obs['points']-CUBE).max() < .02
    assert abs(obs['height']-.08) < .01


def test_template_policy_is_library_pose_without_noise():
    pol = H.load_policy(ROOT/'risk_mvp/frontend/policies/template.py')
    obs = dict(center=np.zeros(3), points=CUBE, height=.08, attempt=0)
    p = pol.plan(obs)
    ref = L.palm_pose(L.Primitive('tripod', 0, 0, 'M'), CUBE)
    assert np.allclose(p['offset'], ref['offset']) and np.allclose(p['quat'], ref['quat'])
    edit = H.load_policy(ROOT/'risk_mvp/frontend/policy.py')
    q = edit.plan(obs)
    assert np.allclose(q['offset'], p['offset']) and edit.retry(obs, {}) is None


def test_validate_limits():
    ok = dict(finger_set='tripod', offset=[0, .05, .02], quat=[2, 0, 0, 0])
    p, err = api.validate(ok)
    assert err is None and np.isclose(np.linalg.norm(p['quat']), 1) and p['forces'] == dict(thumb=2., index=1., middle=1.)
    assert np.allclose(p['approach'], api.APPROACH_DEFAULT)
    bad = [dict(ok, finger_set='fist'), dict(ok, offset=[0, .3, 0]), dict(ok, quat=[0, 0, 0, 0]),
           dict(ok, approach=[0, 0, .5]), dict(ok, approach=[.1, 0, 0]), dict(ok, forces=dict(thumb=10.)),
           dict(ok, forces=dict(ring=1.)), dict(ok, offset=[np.nan, 0, 0]), 'tripod']
    for b in bad:
        assert api.validate(b)[0] is None, b
    p, _ = api.validate(dict(ok, forces=dict(index=1.5), approach=[.05, 0, .08]))
    assert p['forces']['index'] == 1.5 and p['forces']['thumb'] == 2.


def test_layouts_deterministic_and_ranges():
    a, b = H.layouts('teacup', 6, 0), H.layouts('teacup', 6, 0)
    assert all(np.allclose(x['shift_xy'], y['shift_xy']) and x['yaw_deg'] == y['yaw_deg'] for x, y in zip(a, b))
    assert H.layouts('teacup', 6, 1)[0]['yaw_deg'] != a[0]['yaw_deg']
    assert H.layouts('paper_cup', 6, 0)[0]['yaw_deg'] != a[0]['yaw_deg']
    for l in a:
        assert 0 <= l['yaw_deg'] < 360 and np.abs(l['shift_xy']).max() <= .01 and .6 <= l['mu'] <= 1
        assert .8 <= l['mass_factor'] <= 1.2


def test_outcomes_and_stages():
    assert H.outcome_of(row()) == 'held'
    assert H.outcome_of(row(ik_err_align=.05, lift_m=0.)) == 'ik_unreachable'
    assert H.outcome_of(row(ik_err_align=.05)) == 'held'          # held counts, however the hand got there
    assert H.outcome_of(row(pre_touch=True)) == 'pre_touch'
    assert H.outcome_of(row(first_loss=('thumb', 'never touched'), hold_contact_frac=dict(thumb=0.))) == 'never_touched'
    assert H.outcome_of(row(lift_m=.01)) == 'no_lift'
    assert H.outcome_of(row(broke=True)) == 'broke'                # broken counts as not held, even if lifted
    assert H.stages_of('broke') == dict(reach=True, touch=True, held=False)
    assert H.stages_of('held') == dict(reach=True, touch=True, held=True)
    assert H.stages_of('lost_lift') == dict(reach=True, touch=True, held=False)
    assert H.stages_of('pre_touch') == dict(reach=True, touch=False, held=False)
    assert H.stages_of('table') == dict(reach=False, touch=False, held=False)
    assert H.retryable('pre_touch', row())
    assert not H.retryable('pre_touch', row(close_shift_mm=5.))
    assert not H.retryable('lost_lift', row())


class RetryPolicy:
    """First attempt: tripod (fails with pre_touch on even layouts); retry: wrap."""
    seen = []

    @staticmethod
    def plan(obs):
        return api.library_pose(obs, 'tripod')

    @classmethod
    def retry(cls, obs, report):
        cls.seen.append(report)
        assert obs['attempt'] == 1 and report['outcome'] == 'pre_touch'
        return api.library_pose(obs, 'wrap')


def test_evaluate_with_retries_and_errors():
    lays = H.layouts('teacup', 4, 0)

    def decide(e, p):
        if p['finger_set'] == 'tripod' and e % 2 == 0:
            return row(pre_touch=True)
        return row()
    fr = FakeRunner(lays, decide)
    RetryPolicy.seen = []
    recs = H.evaluate_object('teacup', RetryPolicy, lays, fr, seed=0, log=lambda *a: None)
    assert fr.calls == [[0, 1, 2, 3], [0, 2]]
    assert [r['n_attempts'] for r in recs] == [2, 1, 2, 1]
    assert all(r['final'] == 'held' and r['held'] for r in recs)
    assert [r['first'] for r in recs] == ['pre_touch', 'held', 'pre_touch', 'held']
    assert len(RetryPolicy.seen) == 2
    s = H.summarize(recs)
    assert s['all']['held'] == 1 and s['all']['first_held'] == .5 and s['all']['mean_attempts'] == 1.5
    assert 'held' in H.format_summary(s)

    class Bad:
        @staticmethod
        def plan(obs):
            if obs['center'][0] > 0:
                raise RuntimeError('boom')

        @staticmethod
        def retry(obs, report):
            return None
    recs = H.evaluate_object('teacup', Bad, lays, FakeRunner(lays, decide), seed=0, log=lambda *a: None)
    assert all(r['final'] == 'policy_error' and not r['reach'] for r in recs)

    class Invalid(Bad):
        @staticmethod
        def plan(obs):
            return dict(finger_set='tripod', offset=[1, 0, 0], quat=[1, 0, 0, 0])
    recs = H.evaluate_object('teacup', Invalid, lays, FakeRunner(lays, decide), seed=0, log=lambda *a: None)
    assert all(r['final'] == 'invalid_plan' for r in recs)


def test_retry_stops_after_max_attempts_and_no_retry_when_moved():
    lays = H.layouts('teacup', 2, 0)

    class Always:
        @staticmethod
        def plan(obs):
            return api.library_pose(obs, 'tripod')

        @staticmethod
        def retry(obs, report):
            return api.library_pose(obs, 'tripod')
    fr = FakeRunner(lays, lambda e, p: row(pre_touch=True, close_shift_mm=0. if e == 0 else 9.))
    recs = H.evaluate_object('teacup', Always, lays, fr, seed=0, log=lambda *a: None)
    assert recs[0]['n_attempts'] == H.MAX_ATTEMPTS and recs[1]['n_attempts'] == 1


def test_compare_writes_figure(tmp_path):
    from risk_mvp.frontend import eval_stages as ES
    lays = H.layouts('teacup', 3, 0)
    recs = H.evaluate_object('teacup', RetryPolicy, lays, FakeRunner(lays, lambda e, p: row()), 0, lambda *a: None)
    for name in ('template', 'agent'):
        d = tmp_path/name
        d.mkdir()
        (d/'results.json').write_text(json.dumps(dict(split='train', objects=['teacup'], layouts_per_object=3,
                                                      summary=H.summarize(recs))))
    out = tmp_path/'cmp'
    ES.cmd_compare(type('A', (), dict(runs=[f'template={tmp_path/"template"}', f'agent={tmp_path/"agent"}'],
                                      out=str(out)))())
    md = (out/'compare.md').read_text()
    assert (out/'compare.png').stat().st_size > 1000 and 'agent' in md
    assert '| train | teacup | 100% | 100% |' in md


def test_splits_disjoint_and_known():
    from risk_mvp.objects import CATALOG, load
    tr, ho, ex = set(H.SPLITS['train']), set(H.SPLITS['holdout']), set(H.SPLITS['extra'])
    assert len(tr) == 12 and len(ho) == 4 and not tr & ho and not (tr | ho) & ex
    assert all(o in CATALOG for o in tr | ho | ex)
    groups = [CATALOG[o]['group'] for o in H.SPLITS['train']]
    assert sorted(set(groups)) == ['deformable', 'fragile', 'hard', 'local'] and all(groups.count(g) == 3 for g in set(groups))
    assert sorted(CATALOG[o]['group'] for o in ho) == ['deformable', 'fragile', 'hard', 'local']
    assert set(H.SPLIT_SEED) == set(H.SPLITS) and set(H.SCORED_BY_TASK) == {'holdout', 'extra'}


def test_rigid_breads_install_and_load(tmp_path):
    from risk_mvp import objects as O
    for oid in ('bread_cinnamon_roll_rigid', 'bread_braid_rigid', 'bread_kaiser_rigid', 'bread_sesame_ring_rigid',
                'bread_semmel_rigid'):
        O.download([oid], root=tmp_path)
        info = O.load(oid, root=tmp_path)
        ext = np.asarray(info['extent_m'])
        assert .015 < ext[2] < .06 and .05 < ext[:2].max() < .1, (oid, ext)
        assert .01 < info['mass_kg'] < .05 and info['strength_range_N'] == O.CATEGORIES['bread']


def test_hold_forces_scale_with_mass_and_friction():
    light = H.hold_forces(dict(thumb=2., index=1., middle=1.), 'tripod', .02, .8)
    assert light == dict(thumb=2., index=1., middle=1.)                  # the plan already holds a light object
    can = H.hold_forces(dict(thumb=2., index=1., middle=1.), 'tripod', .349, .6)
    need = H.HOLD_K*.349*H.G/(2*.6)
    assert np.isclose(can['thumb'], need, atol=1e-3) and np.isclose(can['index'], need/2, atol=1e-3)
    pinch = H.hold_forces(dict(thumb=2., index=2.), 'pinch', .349, .6)
    assert np.isclose(pinch['index'], pinch['thumb'])
    assert H.hold_forces(dict(thumb=20., index=1., middle=1.), 'tripod', .349, .6)['thumb'] == 20.  # larger plan kept


def test_attempt_records_forces_used():
    lays = H.layouts('teacup', 2, 0)
    used = dict(thumb=5., index=2.5, middle=2.5)
    recs = H.evaluate_object('teacup', RetryPolicy, lays, FakeRunner(lays, lambda e, p: row(forces_used=used)), 0,
                             lambda *a: None)
    assert all(t['forces_used'] == used for r in recs for t in r['attempts'])
    recs = H.evaluate_object('teacup', RetryPolicy, lays, FakeRunner(lays, lambda e, p: row()), 0, lambda *a: None)
    assert all(t['forces_used'] == t['plan']['forces'] for r in recs for t in r['attempts'])


def test_holdout_guard(monkeypatch):
    from risk_mvp.frontend import eval_stages as ES
    monkeypatch.delenv('FRONTEND_HOLDOUT', raising=False)
    for split in ('holdout', 'extra'):
        with pytest.raises(SystemExit):
            ES.cmd_run(type('A', (), dict(split=split, objects=None))())


def test_locked_files_exist():
    for p in H.LOCKED:
        assert (ROOT/p).exists(), p


def test_first_observations_match_evaluation():
    lays = H.layouts('teacup', 3, 0)
    seen = []

    class Rec:
        @staticmethod
        def plan(obs):
            seen.append(obs)
            return api.library_pose(obs, 'tripod')

        @staticmethod
        def retry(obs, report):
            return None
    fr = FakeRunner(lays, lambda e, p: row())
    H.evaluate_object('teacup', Rec, lays, fr, 0, lambda *a: None)
    for a, b in zip(H.first_observations('teacup', lays, fr, 0), seen):
        assert np.allclose(a['center'], b['center']) and np.allclose(a['points'], b['points'])


def test_layout_thresholds_in_category_range():
    for oid in ('015_peach', 'bread_semmel_rigid', 'glass_cup'):
        lo, hi = H.threshold_range(oid)
        th = [l['threshold_N'] for l in H.layouts(oid, 40, 3)]
        assert all(lo <= t <= hi for t in th) and len(set(th)) == 40
        assert th == [l['threshold_N'] for l in H.layouts(oid, 40, 3)]


def test_force_module_v2_hold_and_cap():
    from risk_mvp.frontend import moduleb as MB
    tri = dict(thumb=2., index=1., middle=1.)
    can = MB.finger_forces(tri, dict(mass_kg=.349, safe_force_N=[30., 80.]))
    need = MB.K_SLIP*.349*MB.G/(2*MB.MU_HAT)
    assert can['forces']['thumb'] == pytest.approx(min(need, MB.FMAX_N), abs=1e-3) and not can['limited_by_damage']
    assert can['forces']['index'] == pytest.approx(can['forces']['middle'])
    peach = MB.finger_forces(tri, dict(mass_kg=.033, safe_force_N=[.5, 2.]))
    assert peach['limited_by_damage'] and peach['forces']['thumb'] == pytest.approx(peach['cap_N'], abs=1e-3)
    assert peach['cap_N'] == pytest.approx(np.exp(-1.6449*MB.SIGMA), rel=1e-3)        # median 1 N, 5 % quantile
    assert all(v >= MB.MIN_N for v in peach['forces'].values())
    light = MB.finger_forces(dict(thumb=2., index=2.), dict(mass_kg=.005, safe_force_N=[10., 20.]))
    assert light['forces'] == dict(thumb=MB.MIN_N, index=MB.MIN_N)


def test_astra_truth_props():
    from risk_mvp.frontend import astra_props as AP
    t = AP.truth_props(['015_peach', 'bread_semmel_rigid'])
    assert t['015_peach']['safe_force_N'] == [.5, 2.] and t['bread_semmel_rigid']['mass_kg'] == pytest.approx(.026)


def test_astra_combine_and_parse():
    from risk_mvp.frontend import astra_props as AP
    a = AP.parse('x {"name": "roll", "material": "bread", "mass_g": 30, "safe_force_N": [4, 1], "confidence": 0.5}')
    assert a['safe_force_N'] == [1., 4.]
    b = dict(a, mass_g=50., safe_force_N=[4., 16.])
    m = AP.combine([a, None, b, dict(a, mass_g=40.)])
    assert m['mass_kg'] == pytest.approx(.04) and m['answers'] == 3
    assert m['safe_force_N'][0] == pytest.approx((1*1*4)**(1/3)) and m['safe_force_N'][1] == pytest.approx((4*4*16)**(1/3))
    assert set(AP.all_objects()) == set(H.SPLITS['train']) | set(H.SPLITS['holdout']) | set(H.SPLITS['extra'])


def test_slip_loop_raises_force_only_while_slipping_and_up_to_limit():
    from risk_mvp.frontend import moduleb as MB
    fingers, E = ('thumb', 'index', 'middle'), 3
    targets = {f: np.full(E, v) for f, v in dict(thumb=.5, index=.25, middle=.25).items()}
    loop = MB.SlipLoop(fingers, targets, envs=[0, 1], start=dict(thumb=.5), cap_hi=1.)
    pos = np.zeros((E, 3))
    loop.update('close', None)
    for t in range(40):
        pos[0, 2] -= .001                    # env 0 slides 1 mm per tick (60 mm/s); env 1 still; env 2 not ours
        pos[2, 2] -= .001
        loop.update('lift', pos.copy())
    assert targets['thumb'][0] == pytest.approx(1.) and targets['index'][0] == pytest.approx(.5)   # ratio kept
    assert targets['thumb'][1] == .5 and targets['thumb'][2] == .5
    s = loop.summary(0)
    assert s['at_limit'] and s['grows'] > 0 and loop.summary(1)['slip_ticks'] == 0
    heavy = MB.SlipLoop(fingers, {f: np.full(1, 17.) for f in fingers}, [0], dict(thumb=17.), cap_hi=1.)
    assert heavy.limit == 17.                # never below the open-loop start
    assert MB.belief_cap_hi([.5, 2.]) == pytest.approx(1.)


def test_slip_calib_on_synthetic_traces(tmp_path):
    import pickle
    from risk_mvp.frontend import slip_calib as SC
    T, pre = 200, 30
    phase = np.array(['close']*pre+['lift']*60+['hold']*(T-pre-60))

    def tr(slide_mm_per_tick):
        pos = np.zeros((T, 3), np.float32)
        pos[pre:, 2] = -np.arange(T-pre)*slide_mm_per_tick/1000
        return dict(finger_set='tripod', fingers=['thumb', 'index', 'middle'], phase=phase, rel_pos=pos,
                    rel_R=np.tile(np.eye(3, dtype=np.float32), (T, 1, 1)), fn=np.ones((T, 3), np.float32),
                    ft=np.full((T, 3), .2, np.float32), has=np.ones((T, 3), np.float32))
    d = tmp_path/'run'
    (d/'traces').mkdir(parents=True)
    recs = [dict(object='obj', layout=i, attempts=[dict(outcome=oc)]) for i, oc in enumerate(['held', 'lost_lift'])]
    (d/'results.json').write_text(json.dumps(dict(records=recs)))
    with open(d/'traces'/'obj.pkl', 'wb') as f:
        pickle.dump({0: tr(0.), 1: tr(.23)}, f)
    items = SC.load([d])
    assert [x['label'] for x in items] == ['stable', 'slip']
    rows, ok, S = SC.evaluate(items, .1)
    best = [r for r in ok if r['kind'] == 'disp' and r['params'] == [1.]][0]
    assert best['caught'] == 1. and best['false_alarm'] == 0.
    assert S[1]['t_fail'] == 14                               # 0.23 mm per tick passes 3 mm at tick 14
    ratio = [r for r in rows if r['kind'] == 'ratio' and r['params'] == [.3, 1]][0]
    assert ratio['caught'] == 0. and ratio['false_alarm'] == 0.


def test_grip_loop_follows_friction_use():
    from risk_mvp.frontend import moduleb as MB
    fingers, E = ('thumb', 'index', 'middle'), 3
    targets = {f: np.full(E, v) for f, v in dict(thumb=.5, index=.25, middle=.25).items()}
    loop = MB.GripLoop(fingers, targets, envs=[0, 1], start=dict(thumb=.5), cap_hi=1.)
    fn = np.ones((E, 3))
    ft = np.array([[.9, .1, .1], [.3, .3, .3], [.9, .9, .9]])       # env 0 near its friction limit, env 1 easy
    loop.update_forces('close', fn, ft)
    assert targets['thumb'][0] == .5                                  # only lift and hold
    loop.update_forces('lift', fn, ft)
    assert targets['thumb'][0] == pytest.approx(.5*MB.GRIP_MAX_STEP) and targets['index'][0] == pytest.approx(.25*MB.GRIP_MAX_STEP)
    assert targets['thumb'][1] == .5 and targets['thumb'][2] == .5   # below target; env 2 not ours
    for _ in range(10):
        loop.update_forces('hold', fn, ft)
    assert targets['thumb'][0] == pytest.approx(1.) and loop.summary(0)['at_limit']
    ft2 = ft.copy(); ft2[0, 0] = .5
    t0 = targets['thumb'][0]
    loop.update_forces('hold', np.full((E, 3), 1.), ft2)
    assert targets['thumb'][0] == t0                                  # never down, never above the limit


def test_grip_loop2_uses_whole_grasp_friction_and_low_start():
    from risk_mvp.frontend import moduleb as MB
    tri = dict(thumb=2., index=1., middle=1.)
    lo = MB.finger_forces(tri, dict(mass_kg=.15, safe_force_N=[12., 33.]), k=MB.K_START)
    hi = MB.finger_forces(tri, dict(mass_kg=.15, safe_force_N=[12., 33.]))
    assert lo['forces']['thumb'] == pytest.approx(hi['forces']['thumb']*MB.K_START/MB.K_SLIP, rel=1e-3)
    fingers, E = ('thumb', 'index', 'middle'), 2
    targets = {f: np.full(E, v) for f, v in dict(thumb=.5, index=.25, middle=.25).items()}
    loop = MB.GripLoop2(fingers, targets, envs=[0, 1], start=dict(thumb=.5), cap_hi=2.)
    fn = np.array([[1., .1, 1.], [1., 1., 1.]])
    ft = np.array([[.2, .09, .2], [.6, .6, .6]])        # env 0: one light finger near its limit, grasp fine overall
    loop.update_forces('lift', fn, ft)
    assert targets['thumb'][0] == .5                     # per-finger max would be 0.9, the grasp's use 0.24
    assert targets['thumb'][1] == pytest.approx(.5*min(.6/MB.R_TARGET2, MB.GRIP_MAX_STEP))


def test_e2e_fixed_allocator_and_snapshot_and_summary(tmp_path):
    from risk_mvp import episode as EP
    from risk_mvp.frontend import e2e
    real = EP.Allocator
    try:
        e2e.install_fixed()
        e2e.install_fixed()                                  # idempotent
        rep = EP.Allocator(None, 4, mode='fixed').solve(w_ext=None, mu=.5)
        assert rep['finger_normal'] == dict(thumb=2., index=1., middle=1.) and rep['feasible']
    finally:
        EP.Allocator = real
        EP._e2e_fixed = False

    class Part:
        def region_of(self, p):
            return (np.asarray(p)[..., 2] > 0).astype(int)
    E = 2
    cap = dict(q=np.zeros((E, 18)), target=np.ones((E, 18)), kp=np.ones((E, 18)), obj_pos_file=np.zeros((E, 3)),
               obj_quat=np.tile([1., 0, 0, 0], (E, 1)), obj_center=np.zeros((E, 3)),
               point_obj={f: np.array([[.01, 0, .02], [.01, 0, -.02]]) for f in e2e.FINGERS},
               normal_obj={f: np.array([[-1., 0, 0], [0, 0, 0]]) for f in e2e.FINGERS},
               fn={f: np.array([1., 2.]) for f in e2e.FINGERS})
    risk = dict(k_regions=4, partition_seed=3, partition_separate=[[0, 0, 0], [0, 0, 1]])
    s = e2e.snapshot_from(cap, 1, 'x', risk, Part(), 'tripod', 1)
    assert s['k_regions'] == 4 and s['partition_seed'] == 3
    assert s['contacts']['thumb']['region'] == 0 and s['contacts']['thumb']['fn'] == 2.
    assert abs(np.linalg.norm(s['contacts']['index']['normal_obj'])-1) < 1e-9   # degenerate normal replaced
    rows = [dict(object=o, method=m, grasp=g, success=ok, broke=not ok and m == 'fixed', dropped=not ok and m != 'fixed')
            for o in ('a', 'b') for m in ('fixed', 'bayes') for g in range(3)
            for ok in [m == 'bayes' and g > 0 or o == 'b']]
    S = e2e.summarise(rows, ['fixed', 'bayes'])
    assert S['grasps'] == 3 and S['methods']['bayes']['by_grasp']['success'] == [.5, 1., 1.]
    assert S['methods']['fixed']['by_object']['a']['broke'] == 1.
    assert S['methods']['bayes']['by_object_first_last']['a'] == dict(first=0., last=1.)
    assert 'bayes' in e2e.report(S)
    e2e.plot(S, tmp_path/'e2e.png')
    assert (tmp_path/'e2e.png').exists()


def test_e2e_strength_override():
    from risk_mvp import objects as O
    from risk_mvp.frontend import e2e
    old = dict(O.CATEGORIES)
    try:
        ch = e2e.set_strength(['glass=10,30', 'porcelain=15,40'])
        assert O.CATEGORIES['glass'] == (10., 30.) and ch['porcelain'][1] == [15., 40.]
        assert O.CATEGORIES['soft_fruit'] == old['soft_fruit']
        with pytest.raises(SystemExit):
            e2e.set_strength(['nope=1,2'])
    finally:
        O.CATEGORIES.clear()
        O.CATEGORIES.update(old)


def test_e2e_censorbayes_cards_and_hazard():
    """Live-instance cards have the training layout, and a (barely trained) ensemble returns allocator hazards."""
    torch = pytest.importorskip('torch')
    from risk_mvp import censor_bayes as CB, multi_data as MD
    from risk_mvp.allocator import GRID_N
    from risk_mvp.risk_model import TACT_DIM
    from risk_mvp.frontend import e2e
    K = 5
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0,
               vlm={'1': dict(label='fragile', confidence=.8, reason='soft spot')},
               vlm_object=dict(strength='fragile', safe_force_N=[1., 3.]))
    tact = np.zeros((K, TACT_DIM))
    arc = [dict(region=1, broke=False, lower=1.5, upper=np.inf, max_force=1.5, hist=None)]
    s = e2e.cb_samples([rec, rec], '012_strawberry', [(tact, {}, {}), (tact, {}, {})], [[], arc])
    cfg = MD.multi_config()
    assert s[0]['cards'].shape == (K, cfg.region_dim) and s[0]['obj']['group'] == 'local'
    assert s[1]['arc_rows'] == arc and e2e.group_of('goose_egg_lying') == 'hard'
    train = [dict(obj=dict(oid='o', group='local', thr=np.full(K, 2.)), cards=s[0]['cards'],
                  rows=[dict(region=1, broke=True, lower=1., upper=3.)], arc_rows=[])]*4
    gp = dict(local=dict(median_N=2., sigma_obj=.5, sigma_region=.2))
    ens = CB.Ensemble([CB.train_one(train, gp, steps=2, batch_size=2)], train, gp)
    H = ens.hazard(s, K).numpy()
    assert H.shape == (2, K, len(GRID_N)) and np.all(np.diff(H, axis=-1) >= -1e-6)
    # the eval_seq hook: --model <train-cb file> loads the ensemble and answers model_hazard with it
    from risk_mvp import eval_seq as ES
    real = ES.load_model, ES.model_hazard
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            torch.save(dict(ensemble=ens, group_priors=gp), Path(d)/'cb.pt')
            e2e.install_censorbayes()
            m, cfg_, novlm = ES.load_model(Path(d)/'cb.pt')
        assert cfg_ == 'censorbayes' and not novlm
        with torch.device('meta'):         # Genesis makes another device torch's default: the hook must not care
            H2 = ES.model_hazard(m, cfg_, novlm, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [arc], .5)
        assert H2.shape == (1, K, len(GRID_N))
        brk = [dict(region=1, broke=True, lower=.3, upper=.45, max_force=.45, hist=None)]*3
        with tempfile.TemporaryDirectory() as d:
            torch.save(dict(ensemble=ens, group_priors=gp), Path(d)/'cb.pt')
            m0, cfg0, _ = ES.load_model(str(Path(d)/'cb.pt')+e2e.NOUPDATE)
        assert cfg0 == 'censorbayes_noupdate'
        upd = ES.model_hazard(m, cfg_, False, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [brk], .5)
        no = ES.model_hazard(m0, cfg0, False, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [brk], .5)
        pri = ES.model_hazard(m0, cfg0, False, [rec], '012_strawberry', np.zeros((K, 8)), [(tact, {}, {})], [[]], .5)
        assert np.allclose(no, pri) and not np.allclose(upd, pri)     # no update: the earlier grasps are ignored
    finally:
        ES.load_model, ES.model_hazard = real
        ES._e2e_cb = False


def test_e2e_censorbayes_handwritten_base():
    """train-cb --base handwritten: an untrained ensemble is the handwritten prior + exact update (the 'bayes' method),
    and a group-prior ensemble is untouched by the patch."""
    torch = pytest.importorskip('torch')
    from risk_mvp import bayes_prior as BP, censor_bayes as CB
    from risk_mvp.frontend import e2e
    from risk_mvp.risk_model import TACT_DIM
    K = 5
    vlm = {'1': dict(label='fragile', confidence=.8, reason='soft spot'), '3': dict(label='strong', confidence=.6)}
    vobj = dict(strength='fragile', safe_force_N=[.5, 2.], confidence=.7)
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0, vlm=vlm, vlm_object=vobj)
    tact = np.zeros((K, TACT_DIM))
    arc = [dict(region=1, broke=True, lower=.2, upper=.6, max_force=.6, hist=None),
           dict(region=0, broke=False, lower=.8, upper=np.inf, max_force=.8, hist=None)]
    s = e2e.cb_samples([rec, rec], '012_strawberry', [(tact, {}, {})]*2, [[], arc])
    e2e.install_hw_base()
    gp = dict(local=dict(median_N=1.5, sigma_obj=.6, sigma_region=.2))
    net = CB.PriorNet(s[0]['cards'].shape[1]).eval()           # zero-initialised heads: no correction
    hw = CB.Ensemble([net], s, dict(gp, **{e2e.HW_BASE: True}))
    mu_s, sd_s, mu_d, sd_d, _, _ = hw.params(s, K)
    ref = BP.prior_params(vlm, vobj, K)
    assert np.isclose(mu_s[0].item(), ref[0]) and np.isclose(sd_s[0].item(), ref[1])
    assert np.allclose(mu_d[0].numpy(), ref[2], atol=1e-6) and np.allclose(sd_d[0].numpy(), ref[3], atol=1e-6)
    med_cb = np.exp((CB.X[None, None]*hw.logpost(s, K)[0].exp()).sum(-1).numpy())     # geometric posterior means
    for b, rows in enumerate(([], arc)):                    # the handwritten 'bayes' belief, on its own grid
        med_bp = np.exp(BP.posterior(vlm, vobj, K, rows)@BP.X)
        assert np.allclose(med_cb[b], med_bp, rtol=.03), (b, med_cb[b], med_bp)
    assert med_cb[1, 1] < med_cb[0, 1] < med_cb[0, 0]          # fragile region lower; a break lowers it further
    grp = CB.Ensemble([net], s, gp)                            # the group prior: as before
    assert np.isclose(grp.params(s, K)[0][0].item(), np.log(1.5))
    train = [dict(s[0], rows=[dict(region=1, broke=True, lower=.2, upper=.6)], arc_rows=[])]*4
    net2 = CB.train_one(train, dict(gp, **{e2e.HW_BASE: True}), steps=2, batch_size=2)    # trains through the patch
    assert np.isfinite(CB.Ensemble([net2], train, dict(gp, **{e2e.HW_BASE: True})).hazard(s, K).numpy()).all()


def test_e2e_dump_cards(tmp_path):
    """Task T: the first-grasp cards and the beliefs (models, input ablations, handwritten) are dumped once per object."""
    torch = pytest.importorskip('torch')
    import json
    from risk_mvp import censor_bayes as CB
    from risk_mvp.frontend import e2e
    from risk_mvp.risk_model import TACT_DIM
    K = 4
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0, mass_kg=.1,
               vlm={'1': dict(label='fragile', confidence=.8, reason='soft spot')},
               vlm_object=dict(strength='normal', safe_force_N=[2., 8.]))
    tact = np.zeros((K, TACT_DIM))
    tact[[0, 1]] = [.3, 1., 0.]
    settle = [(tact, {}, {'thumb': 0, 'index': 1, 'middle': 1})]*2
    s = e2e.cb_samples([rec], '014_lemon', settle[:1], [[]])
    e2e.install_hw_base()
    gp = dict(local=dict(median_N=1.5, sigma_obj=.6, sigma_region=.2))
    hw = CB.Ensemble([CB.PriorNet(s[0]['cards'].shape[1]).eval()], s, dict(gp, **{e2e.HW_BASE: True}))
    grp = CB.Ensemble([CB.PriorNet(s[0]['cards'].shape[1]).eval()], s, gp)
    e2e.DUMP = dict(path=tmp_path/'cards.jsonl', models=[('Q', grp)], tact_mean={'local': np.array([.2, 1., 0.])})
    try:
        e2e.install_censorbayes()
        from risk_mvp import eval_seq as ES
        ES.model_hazard(hw, 'censorbayes', False, [rec]*2, '014_lemon', np.zeros((K, 8)), settle, [[], []], .5)
        ES.model_hazard(hw, 'censorbayes', False, [rec]*2, '014_lemon', np.zeros((K, 8)), settle,
                        [[dict(region=1, broke=False, lower=1., upper=np.inf, max_force=1., hist=None)], []], .5)
    finally:
        e2e.DUMP = None
    rows = [json.loads(l) for l in open(tmp_path/'cards.jsonl')]
    assert len(rows) == 2 and rows[0]['object'] == '014_lemon' and rows[0]['group'] == 'local'
    m = rows[0]['models']
    assert set(m) == {'S', 'Q', 'S_no_touch', 'S_train_touch', 'S_no_text'}
    assert np.allclose(m['S']['median_N'], rows[0]['handwritten']['median_N'], rtol=1e-3)     # untrained = handwritten
    assert np.isclose(m['Q']['median_N'][0], 1.5, rtol=1e-3)                                    # untrained = group prior
    assert m['S']['median_N'][1] < m['S']['median_N'][0] and len(rows[0]['touch']) == K


def test_e2e_censorbayes_hazard_is_convex_for_the_allocator():
    """The allocator reads hazards as the max of affine pieces: the CensorBayes hazard handed to it must be convex,
    or a saturated far-out piece reads as a huge hazard at every force (tasks Q-S: allocator infeasible)."""
    torch = pytest.importorskip('torch')
    from risk_mvp import bayes_prior as BP, censor_bayes as CB, eval_seq as ES
    from risk_mvp.allocator import GRID_N, pwl_from_hazard
    from risk_mvp.frontend import e2e
    from risk_mvp.risk_model import TACT_DIM
    K = 4
    vobj = dict(strength='normal', safe_force_N=[2., 8.])
    rec = dict(thresholds_N=[2.]*K, condition='plain', variant='a', instance=0, vlm={}, vlm_object=vobj)
    tact = np.zeros((K, TACT_DIM))
    s = e2e.cb_samples([rec], '014_lemon', [(tact, {}, {})], [[]])
    e2e.install_hw_base()
    gp = {'local': dict(median_N=1.5, sigma_obj=.6, sigma_region=.2), e2e.HW_BASE: True}
    ens = CB.Ensemble([CB.PriorNet(s[0]['cards'].shape[1]).eval()], s, gp)
    e2e.install_censorbayes()
    H = ES.model_hazard(ens, 'censorbayes', False, [rec], '014_lemon', np.zeros((K, 8)), [(tact, {}, {})], [[]], .5)[0]
    assert np.all(np.diff(np.diff(H, axis=-1)/np.diff(GRID_N), axis=-1) >= -1e-9)          # convex
    a, b = pwl_from_hazard(H)
    i = int(np.argmin(abs(GRID_N-2.)))
    assert np.isclose((a*GRID_N[i]+b).max(-1)[0], H[0, i], rtol=1e-6)                        # the allocator reads H
    Hb = BP.hazard({}, vobj, K, [])                                                            # = handwritten (untrained)
    assert np.isclose(H[0, i], Hb[0, i], rtol=.15) and H[0, i] < 1.     # coarser grid: a little more cautious


def test_soft_e2e_posecoder_plans_every_pastry():
    """Task W1: PoseCoder gives a valid three-finger plan on each SoftVTBench pastry mesh soft_grasp builds."""
    import pytest
    pytest.importorskip('skimage')
    from types import SimpleNamespace
    from risk_mvp import soft_grasp as SG
    from risk_mvp.frontend.soft_e2e import PASTRIES, posecoder_plan
    from risk_mvp.grasp import library as L
    for P in PASTRIES:
        m, _ = SG.object_mesh(SimpleNamespace(radius=.0335, flat_mm=3., shape=f'softvt:soft_pastry{P}', shape_scale=1.))
        p = posecoder_plan(m)
        assert tuple(L.FINGER_SETS[p['finger_set']]['fingers']) == ('thumb', 'index', 'middle')
        assert np.linalg.norm(p['offset']) < .25 and abs(np.linalg.norm(p['quat'])-1) < 1e-6


def test_soft_e2e_wrist_target_drops_soft_grasp_base_offset():
    """W1 bug: soft_grasp's default --offset (the tennis ball's) was added to PoseCoder's pose. Only the jitter stays."""
    from risk_mvp.frontend.soft_e2e import instance_offsets, wrist_targets
    from risk_mvp.soft_grasp import TENNIS_OFFSET
    c, plan = np.array([.5, 0., .1]), np.array([.01, .02, .1])
    assert np.allclose(wrist_targets(c, plan, [TENNIS_OFFSET]*2, TENNIS_OFFSET), c+plan)
    offs = np.asarray(instance_offsets('001'))
    jit = wrist_targets(c, plan, offs, TENNIS_OFFSET)-(c+plan)
    assert offs.shape == (4, 3) and np.abs(jit).max() <= .003 and np.abs(jit).max() > 0


def test_soft_e2e_w2_force_rule_and_rows():
    """W2: thumb target = 5 % quantile of the belief; a survived grasp raises it; d > tau gives a broke row."""
    from risk_mvp.frontend import soft_e2e as W
    q0 = W.thumb_quantile(W.handprior_hazard('001', []))
    row = dict(region=0, broke=False, lower=5., upper=float('inf'), max_force=5., hist=[0.]*30)
    q1 = W.decide('handprior_update', '001', None, [row]*3, None)
    assert 1. < q0 < q1 <= W.THUMB_MAX_N
    assert W.decide('handprior', '001', None, [row]*3, None) == pytest.approx(min(max(q0, W.THUMB_MIN_N), W.THUMB_MAX_N))
    assert W.decide('fixed', '001', None, [], None) == 2*W.FIXED_N
    f = np.r_[np.zeros(5), np.full(50, 3.), np.full(50, 5.)]
    r = W.grasp_row(f, np.r_[np.zeros(80), np.full(25, 9.)], 8.)
    assert r['broke'] and r['upper'] >= r['lower'] > 0
    r = W.grasp_row(f, np.zeros(105), 8.)
    assert not r['broke'] and r['lower'] == pytest.approx(5.) and np.isinf(r['upper'])
    assert W.grasp_row(np.zeros(20), np.zeros(20), 8.) is None


def test_soft_e2e_w2_forcebelief_card_runs_through_censorbayes():
    """The deformable card W2 builds has the training cards' width and goes through a CensorBayes ensemble."""
    from risk_mvp import censor_bayes as CB, multi_data as MD
    from risk_mvp.frontend import soft_e2e as W
    row = dict(region=0, broke=False, lower=5., upper=float('inf'), max_force=5., hist=[0.]*30)
    s = W.forcebelief_sample('001', [.1, .2, 1.], [])
    assert s['cards'].shape == (1, MD.multi_config().region_dim)
    S = []
    for _ in range(4):
        x = W.forcebelief_sample('001', [.1, .2, 1.], [])
        x['rows'] = W._rows_np([row])
        S.append(x)
    ens = CB.train(S, {g: dict(median_N=7., sigma_obj=.3, sigma_region=.05) for g in MD.GROUPS}, members=1, steps=3)
    ens.F, ens.loo = ens.F.to('cpu'), ens.loo.to('cpu')
    t = W.decide('forcebelief_update', '001', [.1, .2, 1.], [row], ens)
    assert W.THUMB_MIN_N <= t <= W.THUMB_MAX_N


def test_soft_e2e_w3_rigid_flow_helpers():
    """W3: ring and little finger hold still until every force-controlled finger touches, then close at the rigid
    episode's speed; the descent is grasp/episode.py's smoothstep."""
    from risk_mvp.frontend import soft_e2e as W
    from risk_mvp.grasp.episode import AUX_SPEED_RAD_S
    cur, goal = np.zeros((2, 4)), np.ones((2, 4))
    out = W.aux_step(cur, goal, [False, True])
    assert np.allclose(out[0], 0) and np.allclose(out[1], AUX_SPEED_RAD_S/60)
    x = cur
    for _ in range(400):
        x = W.aux_step(x, goal, [True, True])
    assert np.allclose(x, goal)
    assert W.smoothstep(0, 60) == 0 and W.smoothstep(60, 60) == 1 and W.smoothstep(30, 60) == pytest.approx(.5)
    assert W.FLOWS == ('soft', 'rigid')


def test_stereo_loc_geometry_round_trip_and_triangulation():
    """Task X: wrist pose <-> camera pose round trip; two-view triangulation of a sphere's silhouette centroid."""
    import numpy as np
    from risk_mvp.frontend import stereo_loc as X
    view = dict(position_m=[.058, 0., -.032], lookat_m=[.70, .02, .73], up=[-.76, -.01, .65],
                resolution=[640, 362], fov_y_deg=58.7)
    mount = X.mount_of(view)
    R = mount[1]
    assert np.allclose(R.T@R, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1.)
    target = np.array([-.5, -.13, .17])
    cams = X.view_cameras(target, roll_deg=90.)
    for pos, Rc in cams:
        wp, wq = X.wrist_for_camera(pos, Rc, mount)
        p2, R2 = X.camera_from_wrist(wp, wq, mount)
        assert np.allclose(p2, pos, atol=1e-9) and np.allclose(R2, Rc, atol=1e-9)
        assert np.allclose(Rc[:, 2], X.unit(target-pos))          # every view looks at the nominal point
    assert np.linalg.norm(cams[0][0]-cams[1][0]) > .1              # real baseline, not along one ray
    K = X.intrinsics(view['resolution'], view['fov_y_deg'])
    centre, rad = target+np.array([.03, -.02, -.01]), .03            # the object is NOT at the nominal point
    rays = []
    for pos, Rc in cams:
        W, Hh = view['resolution']
        u, v = np.meshgrid(np.arange(W)+.5, np.arange(Hh)+.5)
        d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], -1)@Rc.T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        oc = centre-pos
        t = d@oc
        mask = np.linalg.norm(oc-t[..., None]*d, axis=-1) < rad      # pixels whose ray hits the sphere
        c = X.mask_centroid(mask)
        assert np.linalg.norm(c-X.project(K, pos, Rc, centre[None])[0]) < 1.5
        rays.append(X.pixel_ray(K, pos, Rc, c))
    est, gap = X.triangulate(rays)
    assert np.linalg.norm(est-centre) < .002 and gap < .002
    pl = X.placements('014_lemon', 8)
    assert len(pl) == 8 and all(abs(s) <= X.SHIFT_M for p in pl for s in p['shift_xy'])
    assert pl == X.placements('014_lemon', 8)
    seg = np.array([[0, 3, 4], [5, 3, 0]])
    m = X.object_mask(seg, {0: -1, 3: (7, 9), 4: (7, 10), 5: (2, 1)}, 7)
    assert m.tolist() == [[False, True, True], [False, True, False]]
    rows = [dict(object='a', centroid=dict(err_mm=3., err_xy_mm=2., err_z_mm=1.), box=dict(err_mm=6., err_xy_mm=5., err_z_mm=1.)),
            dict(object='a', error='unseen')]
    s = X.summarize(rows)
    assert s['a']['centroid']['pass_rate'] == .5 and s['a']['box']['pass_rate'] == 0. and s['ALL']['seen'] == 1


def test_stereo_loc_mask_png_round_trip(tmp_path):
    """Task X2: masks saved as 1-bit png come back unchanged."""
    import numpy as np
    from PIL import Image
    from risk_mvp.frontend import stereo_loc as X
    m = np.zeros((362, 640), bool)
    m[100:150, 200:260] = True
    X.save_mask(tmp_path/'m.png', m)
    assert (np.asarray(Image.open(tmp_path/'m.png')).astype(bool) == m).all()


def test_stereo_loc_x3_carve_finds_height_of_a_sphere_on_the_table():
    """Task X3: views H (straight down + low side) carve a sphere standing on the table; its centre and height."""
    import numpy as np
    from risk_mvp.frontend import stereo_loc as X
    res, K = (640, 362), X.intrinsics((640, 362), 58.7)
    table = .2
    centre, rad = np.array([-.48, -.15, table+.03]), .03
    views, rays = [], []
    for pos, Rc in X.view_cameras(np.array([-.5, -.1333, table+X.NOMINAL_LIFT_M]), views=X.VIEW_SETS['H']):
        u, v = np.meshgrid(np.arange(res[0])+.5, np.arange(res[1])+.5)
        d = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], -1)@Rc.T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        oc = centre-pos
        mask = np.linalg.norm(oc-(d@oc)[..., None]*d, axis=-1) < rad
        views.append((pos, Rc, mask))
        rays.append(X.pixel_ray(K, pos, Rc, X.mask_centroid(mask)))
    tri, _ = X.triangulate(rays)
    est, shape = X.hull_centre(tri, X.carve(views, K, res, table, tri[:2]), table)
    assert np.linalg.norm(est-centre) < .003
    assert abs(shape['height_m']-2*rad) < .005
    assert X.hull_centre(tri, np.zeros((0, 3)), table) == (None, None)


def test_stereo_loc_x4_located_centre_replaces_the_measured_one(tmp_path):
    """Task X4: the patched observe reports the located centre; world surface points (points + centre) are unchanged."""
    import json
    import numpy as np
    from risk_mvp.frontend import api
    from risk_mvp.frontend import stereo_loc as X
    true_c = np.array([-.5, -.13, .23])
    est = true_c+np.array([.004, -.002, .003])
    (tmp_path/'estimates.json').write_text(json.dumps({'014_lemon': dict(layouts={'0': dict(
        layout=0, nominal_centre=true_c.tolist(), est=est.tolist())})}))
    real = api.observe
    try:
        hull = np.random.default_rng(0).normal(0, .02, (50, 3))
        o0 = real(true_c, hull, np.random.default_rng(1))
        rep = X.install_located_centres(tmp_path/'estimates.json')
        o1 = api.observe(true_c, hull, np.random.default_rng(1))
        assert np.allclose(o1['center'], est)
        assert np.allclose(o1['points']+o1['center'], o0['points']+o0['center'])
        assert rep['located'] == 1
        try:
            api.observe(true_c+.1, hull, np.random.default_rng(1))
            assert False
        except KeyError:
            pass
    finally:
        api.observe = real


def test_stereo_loc_uses_the_calibrated_wrist_intrinsics():
    """2026-12-11 calibration: the wrist view's K is the calibrated one (640x480, off-centre principal point)."""
    import sys
    import numpy as np
    from risk_mvp.frontend import stereo_loc as X
    sys.path.insert(0, str(X.ROOT/'ur7e_xhand_sim'))
    from cameras import load_camera_views
    v = load_camera_views()[0]['wrist']
    K = X.K_of(v)
    assert v['resolution'] == [640, 480]
    assert np.allclose(K, v['intrinsics']) and abs(K[0, 2]-320) > 1
    assert np.allclose(X.K_of(dict(resolution=[640, 362], fov_y_deg=58.7)), X.intrinsics((640, 362), 58.7))


def test_new_objects_sheets_lists_32_and_writes_what_vlm_query_reads(tmp_path):
    """Task censor-A1: 32 new objects; rigid ones get 5 regions (default partition), deformable ones one region and
    a hint; the summary entry has what vlm_query.py reads (regions.centroid, views.plain.regions_seen)."""
    import trimesh
    from risk_mvp.frontend import new_objects_sheets as NS
    objs = NS.new_objects()
    assert len(objs) == 32 and {o['group'] for o in objs} >= {NS.SOFT_GROUP}
    hints = NS.soft_hints(objs)
    assert len(hints) == 8 and '_default' not in hints
    box = trimesh.creation.box(extents=[.06, .04, .1])
    box.apply_translation([0, 0, .05])                      # bottom at z = 0, as the new models
    rigid = next(o for o in objs if o['group'] != NS.SOFT_GROUP)
    hull, part, info = NS.regions_of(rigid, box)
    assert part.k == 5 and info['k'] == 5 and abs(hull.bounds.mean(0)).max() < 1e-6
    rec = NS.summary_entry(rigid, part, {0, 2}, .5, 1., 'x.png')
    assert len(rec['regions']['centroid']) == 5 and rec['views']['plain']['regions_seen'] == [0, 2] and rec['ok']
    soft = next(o for o in objs if o['group'] == NS.SOFT_GROUP)
    assert NS.regions_of(soft, box)[1] is None
    rec = NS.summary_entry(soft, None, {0}, 4., None, 'y.png')
    assert rec['regions']['centroid'] == [[0., 0., 0.]] and not rec['ok']


def test_x5_splits_masses_install_and_report(tmp_path, monkeypatch):
    """Task grasp-X5: the 48-object split in sim ids (old breads -> _rigid), masses from the review in any of its
    shapes, the new objects registered, harness.SPLITS and the carve box replaced, and the old / new report."""
    from risk_mvp import objects as O
    from risk_mvp.frontend import x5, stereo_loc as S
    sp = x5.splits48()
    assert len(sp['train']) == 32 and len(sp['holdout']) == 16 and 'bread_sesame_ring_rigid' in sp['holdout']
    assert sum(o.startswith('new_') for o in sp['train']+sp['holdout']) == 32
    ids = x5.new_ids(x5.readiness())
    for shape in ({'objects': [dict(id=o, mass_g=dict(value=100.)) for o in ids]},
                  [dict(id=o, mass_g=100.) for o in ids], {o: dict(mass_g=dict(value=100.)) for o in ids}):
        (tmp_path/'r.json').write_text(json.dumps(shape))
        assert x5.review_masses(tmp_path/'r.json') == {o: 100. for o in ids}
    (tmp_path/'r.json').write_text(json.dumps([dict(id=o, mass_g=dict(value=None)) for o in ids]))
    with pytest.raises(SystemExit):
        x5.register(x5.review_masses(tmp_path/'r.json'))
    (tmp_path/'r.json').write_text(json.dumps({o: dict(mass_g=dict(value=120.)) for o in ids}))
    old = dict(train=H.SPLITS['train'], holdout=H.SPLITS['holdout']), S.OBJECTS, S.CARVE_XY_M, S.CARVE_TOP_M
    try:
        x5.install(tmp_path/'r.json')
        assert H.SPLITS['train'] == tuple(sp['train']) and S.CARVE_XY_M == .13 and S.CARVE_TOP_M == .22
        assert abs(O.CATALOG['new_01']['mass_kg']-.12) < 1e-9 and H.threshold_range('new_25') == O.CATEGORIES['bread']
        assert len(H.layouts('new_07', 3, 7)) == 3
    finally:
        H.SPLITS.update(old[0])
        S.OBJECTS, S.CARVE_XY_M, S.CARVE_TOP_M = old[1:]
        for o in ids:
            O.CATALOG.pop(o, None)
    for pol, held in (('privileged', (1, 1, 0, 1)), ('located', (1, 0, 0, 1))):
        recs = [dict(object=o, layout=i, held=bool(h), final='held' if h else 'lost_lift')
                for i, (o, h) in enumerate(zip(('teacup', 'teacup', 'new_01', 'new_01'), held))]
        (tmp_path/f'{pol}_train').mkdir()
        (tmp_path/f'{pol}_train'/'results.json').write_text(json.dumps(dict(records=recs)))
    r = x5.report(tmp_path)
    t = {row['objects']: row for row in r['table']}
    assert t['old 16']['privileged'] == 1 and t['old 16']['located'] == .5 and t['new 32']['located'] == .5
    assert t['all 48']['n'] == 4 and r['objects']['new_01']['outcomes'] == {'lost_lift': 1, 'held': 1}


def test_stereo_loc_carve_box_follows_the_module_constants(monkeypatch):
    from risk_mvp.frontend import stereo_loc as S
    K = np.array([[300., 0, 160], [0, 300., 120], [0, 0, 1]])
    view = (np.array([0., 0., 1.]), np.diag([1., -1., -1.]), np.ones((240, 320), bool))
    n_small = len(S.carve([view], K, (320, 240), 0., (0., 0.)))
    monkeypatch.setattr(S, 'CARVE_XY_M', .13)
    monkeypatch.setattr(S, 'CARVE_TOP_M', .22)
    assert len(S.carve([view], K, (320, 240), 0., (0., 0.))) > n_small


def test_x5_table_splits_runs_into_old_and_new(tmp_path):
    from risk_mvp.frontend import x5
    for label, held in (('a', (1, 0, 1, 1)), ('b', (0, 0, 1, 0))):
        recs = [dict(object=o, layout=i, held=bool(h), final='held' if h else 'pre_touch')
                for i, (o, h) in enumerate(zip(('teacup', 'teacup', 'new_10', 'new_10'), held))]
        (tmp_path/label).mkdir()
        (tmp_path/label/'results.json').write_text(json.dumps(dict(records=recs, split='train', seed=7, hold_k=8.,
                                                                  objects=['teacup', 'new_10'])))
    t = x5.table([('a', tmp_path/'a'), ('b', tmp_path/'b')])
    cell = {(r['policy'], r['objects']): r['held'] for r in t['table']}
    assert cell[('a', 'old 16')] == .5 and cell[('b', 'new 32')] == .5 and cell[('a', 'all 48')] == .75
    assert t['objects']['new_10']['b_outcomes'] == {'held': 1, 'pre_touch': 1}


def test_aperture_plan_field_posture_and_close_time():
    """Task grasp-Z: aperture defaults to 0 (the template's open hand, no extra close time), is checked to [0, 1], and
    the episode's open posture is the library's."""
    from risk_mvp.grasp import episode as EP, library as L
    base = dict(finger_set='tripod', offset=[0, 0, .1], quat=[1, 0, 0, 0])
    p, err = api.validate(base)
    assert err is None and p['aperture'] == 0.
    assert api.validate(dict(base, aperture=.6))[0]['aperture'] == .6
    for bad in (-.1, 1.2, 'wide', float('nan')):
        assert api.validate(dict(base, aperture=bad))[0] is None
    for fs in L.FINGER_SETS:
        o = np.asarray(L.template(fs)['open_hand_rad'])
        assert np.allclose(L.open_posture(fs, 0.), o)
        w = L.open_posture(fs, 1.)
        assert np.isclose(w[0], o[0]) and np.isclose(w[1], EP.WIDE_THUMB_ROTA1) and np.allclose(w[2:], 0)
        assert np.allclose(L.open_posture(fs, np.array([0., .5]))[1], (o+w)/2)
        assert EP.extra_close_ticks(o, np.stack([o, o])) == 0
        assert EP.extra_close_ticks(o, np.stack([o, w])) == 60      # thumb rota 1: 0.1 -> -0.3 rad at 0.4 rad/s
    assert H.plan_json(dict(p, aperture=.25))['aperture'] == .25


def test_one_codex_model_everywhere(tmp_path):
    """astra_model.py is the only place the model is set: codex_agent.sh and the Astra scripts' defaults follow it."""
    import os
    import subprocess
    from risk_mvp import astra_model as M
    fake = tmp_path/'codex'
    fake.write_text('#!/bin/sh\necho "$@"\n')
    fake.chmod(0o755)
    out = subprocess.run(['bash', str(ROOT/'risk_mvp/codex_agent.sh'), 'go'], capture_output=True, text=True,
                         env=dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}'), check=True).stdout
    assert f'exec --model {M.MODEL} -c model_reasoning_effort="{M.EFFORT}" go' in out
    for p in ('risk_mvp/vlm_query.py', 'risk_mvp/grasp/vlm_select.py', 'risk_mvp/frontend/astra_props.py'):
        src = (ROOT/p).read_text()
        assert "default=ASTRA_MODEL" in src and "default=ASTRA_EFFORT" in src and 'default=None)' not in src.split(
            "'--model'")[1][:40]


class _FakeGraspScene:
    """Stand-in for scene.GraspScene in run_grasp_episode (no physics): every finger touches from close tick 30 on;
    records every joint target."""

    def __init__(self, E):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'ur7e_xhand_sim'))
        from build_assets import ARM_JOINTS, HAND_JOINTS
        from risk_mvp.force_ctrl import FINGER_JOINTS
        from risk_mvp.grasp import library as L
        self.E, self.t, self.log = E, 0, []
        self.names = ARM_JOINTS+HAND_JOINTS
        self.lower = np.r_[-np.ones(6)*6, L.HAND_LOWER]
        self.upper = np.r_[np.ones(6)*6, L.HAND_UPPER]
        self.effort = np.ones(18)
        self.finger_cols = {f: [self.names.index(j) for j in FINGER_JOINTS[f]] for f in FINGER_JOINTS}
        self.target = np.zeros((E, 18))
        self.close_start = None

    def reset(self, center=None, yaw=None):
        self.t = 0

    def set_gains(self, finger_gain=None, fingers=('thumb', 'index', 'middle')):
        self.kp_env = np.full((self.E, 18), 3.)
        if finger_gain is not None and self.close_start is None:
            self.close_start = self.t

    def object_pose(self):
        return np.zeros((self.E, 3)), np.tile(np.eye(3), (self.E, 1, 1))

    def ik(self, pos, quat):
        return np.zeros((self.E, 6)), np.zeros((self.E, 6))

    def wrist_pose(self):
        return np.zeros((self.E, 3)), np.tile([1., 0, 0, 0], (self.E, 1))

    def q(self):
        return self.target.copy()

    def finger_jacobians(self):
        J = np.zeros((self.E, 6, 2))
        J[:, 0, :] = 1
        return {f: (J, np.zeros((self.E, 3))) for f in self.finger_cols}

    def finger_contacts(self):
        on = self.close_start is not None and self.t-self.close_start >= 30
        c = {f: dict(fn=np.full(self.E, .3 if on else 0.), has=np.full(self.E, on),
                     point=np.tile([.01, 0, 0], (self.E, 1)), normal=np.tile([-1., 0, 0], (self.E, 1)))
             for f in self.finger_cols}
        c.update(other_robot_obj_N=np.zeros(self.E), table_robot_N=np.zeros(self.E))
        return c

    def step(self, tgt):
        self.target = np.array(tgt, float)
        self.log.append(self.target.copy())
        self.t += 1


def _episode(**kw):
    from risk_mvp.grasp import episode as EP, library as L
    sc = _FakeGraspScene(2)
    fs = kw.pop('fs', 'wrap')
    fingers = kw.pop('fingers', L.FINGER_SETS[fs]['fingers'])
    EP.run_grasp_episode(sc, L.template(fs), np.zeros((2, 3)), np.tile([1., 0, 0, 0], (2, 1)), fingers=fingers,
                         targets={f: np.full(2, 1.) for f in fingers}, **kw)
    return np.array(sc.log)


def test_free_hand_defaults_reproduce_the_template_episode():
    """Task grasp-AA: hand_open / hand_close equal to the template's (library.hand_template) give exactly the targets
    of the episode without them (aux ring / little finger included); NaN rows keep the default; a custom close goal
    reaches a non-pressing joint at the close start."""
    from risk_mvp.grasp import library as L
    for fs in L.FINGER_SETS:
        for ap in (0., .6):
            h = L.hand_template(fs, ap)
            base = _episode(fs=fs, apertures=np.full(2, ap))
            kw = dict(hand_close=np.tile(h['hand_close'], (2, 1)))
            if ap == 0:                  # with an aperture the plan keeps it (an explicit open hand decides which
                kw['hand_open'] = np.tile(h['hand_open'], (2, 1))      # non-pressing joints wait from itself)
            assert np.allclose(_episode(fs=fs, apertures=np.full(2, ap), **kw), base), (fs, ap)
            assert np.allclose(_episode(fs=fs, apertures=np.full(2, ap), hand_open=np.full((2, 12), np.nan),
                                        hand_close=np.full((2, 12), np.nan)), base)
    c = L.hand_template('tripod')['hand_close'].copy()
    c[0] = .3                                                   # thumb bend: not pressing, goes there at once
    log = _episode(fs='tripod', hand_close=np.array([c, np.full(12, np.nan)]))
    base = _episode(fs='tripod')
    assert np.isclose(log[-1, 0, 6], .3) and np.allclose(log[:, 1], base[:, 1])
    # a pinch that also presses with the middle finger: its joints are force-controlled (close toward the upper limit)
    log, base = _episode(fs='pinch', fingers=('thumb', 'index', 'middle')), _episode(fs='pinch')
    k0 = 220                                                    # settle + approach + descend + correct ticks
    mid = log[k0:k0+25, 0, 12]
    assert np.all(np.diff(mid) > 0) and np.allclose(np.diff(mid), .4/60)       # closing at 0.4 rad/s, before touch
    assert np.allclose(base[k0:k0+25, 0, 12], L.template('pinch')['closed_hand_rad'][6])


def test_free_hand_plan_validation():
    from risk_mvp.grasp import library as L
    base = dict(finger_set='pinch', offset=[0, 0, .1], quat=[1, 0, 0, 0])
    p, err = api.validate(base)
    assert err is None and p['press'] == ('thumb', 'index') and p['hand_open'] is None
    p, err = api.validate(dict(base, press=['middle', 'thumb', 'index'], forces=dict(middle=1.5),
                               **{k: v for k, v in L.hand_template('pinch').items() if k != 'press'}))
    assert err is None and p['press'] == ('thumb', 'index', 'middle') and p['forces']['middle'] == 1.5
    assert p['forces']['thumb'] == 2. and np.allclose(p['hand_open'], L.open_posture('pinch'))
    for bad in (dict(press=['index', 'middle']), dict(press=['thumb']), dict(press=['thumb', 'ring']),
                dict(hand_open=[0]*11), dict(hand_close=[3.]*12), dict(hand_open=[0.]*12, aperture=.5),
                dict(hand_open=[np.nan]*12)):
        assert api.validate(dict(base, **bad))[0] is None, bad
    assert np.allclose(L.close_goals('wrap', ('thumb', 'index'))[[6, 7]], L.template('wrap')['closed_hand_rad'][6:8])
    # the joint limits are the URDF's
    import xml.etree.ElementTree as ET
    from risk_mvp.frontend import kin
    r = ET.parse(kin.URDF).getroot()
    for i, n in enumerate(kin.URDF_JOINTS):
        lim = r.find(f"joint[@name='{n}']/limit")
        assert np.isclose(float(lim.get('lower')), L.HAND_LOWER[i]) and np.isclose(float(lim.get('upper')), L.HAND_UPPER[i])


def test_kin_forward_kinematics_and_check():
    """Task grasp-AA: the hand's kinematic tree from the URDF, and kin.check on stand-in link points (one point at
    each link origin): a palm inside the object is pre_touch, below the table is table, fingers that never reach
    the object are never_touched, fingertips closing onto it touch."""
    from risk_mvp.frontend import kin
    from risk_mvp.grasp import library as L
    pts = {l: np.zeros((1, 3)) for l in kin.HandModel().collision}
    hand = kin.HandModel(link_points=pts)
    assert kin.DISTAL['middle'] in hand.bodies and hand.body['right_hand_mid_tip'] == 'right_hand_mid_link2'
    T0, q = hand.fk(np.zeros(12)), np.zeros(12)
    q[6] = 1.
    T1 = hand.fk(q)
    assert np.allclose(T0['right_hand_index_rota_link2'], T1['right_hand_index_rota_link2'])
    assert not np.allclose(T0['right_hand_mid_link2'][:3, 3], T1['right_hand_mid_link2'][:3, 3])
    assert np.allclose(T0['right_hand_mid_link1'][:3, 3], T1['right_hand_mid_link1'][:3, 3])   # turns about its origin
    # a 6 cm cube on a table at z = 0, measured centre at (0, 0, .03)
    g = np.stack(np.meshgrid(*[np.linspace(-.03, .03, 5)]*3), -1).reshape(-1, 3)
    obs = dict(center=np.array([0, 0, .03]), points=g, height=.06, attempt=0)
    plan = dict(finger_set='tripod', offset=[0, 0, 0.], quat=[1, 0, 0, 0], approach=[0, 0, .12])
    r = kin.check(obs, plan, hand)
    assert r['predicted'] == 'pre_touch' and 'right_hand_link' in r['pre_touch_bodies']
    assert kin.check(obs, dict(plan, offset=[0, 0, -.2]), hand)['predicted'] == 'table'
    far = kin.check(obs, dict(plan, offset=[.3, 0, .2]), hand)
    assert far['predicted'] == 'never_touched' and set(far['never_touched']) == {'thumb', 'index', 'middle'}
    # put the middle fingertip body's origin just outside a face: it touches at once when closing starts
    T = hand.fk(L.open_posture('tripod'))
    tip = T['right_hand_mid_link2'][:3, 3]
    r = kin.check(obs, dict(plan, offset=np.array([.031, 0, 0])-tip, press=['thumb', 'middle']), hand)
    assert 'middle' in r['touch'] and r['touch']['middle']['tick'] == 0
    assert np.allclose(r['touch']['middle']['normal_in'], [-1, 0, 0], atol=1e-6)


def test_drop_diag_causes_and_report(tmp_path):
    """drop_diag.analyse sorts a failed grasp by force reached / object motion; report writes the tables."""
    import json as _json
    from risk_mvp.frontend import drop_diag as D
    fingers = ['thumb', 'index', 'middle']
    ph = np.array(['close']*30+['lift']*60+['hold']*20)
    T = len(ph)

    def trace(fn_scale=1., rot_at=None, slide=0.):
        R = np.tile(np.eye(3), (T, 1, 1))
        p = np.zeros((T, 3))
        has = np.ones((T, 3), bool)
        if rot_at is not None:
            c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
            R[rot_at:] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            has[rot_at+1:, 1] = False
        if slide:
            p[60:, 2] = -slide
            has[61:, 0] = False
        return dict(fingers=fingers, phase=ph, fn=np.full((T, 3), 4.*fn_scale), has=has, rel_pos=p, rel_R=R)
    cap = dict(touch={f: np.array([True]) for f in fingers},
               point_obj={'thumb': np.array([[.03, 0, .02]]), 'index': np.array([[-.03, .01, .02]]),
                          'middle': np.array([[-.03, -.01, .02]])},
               normal_obj={'thumb': np.array([[1., 0, 0]]), 'index': np.array([[-1., 0, 0]]),
                           'middle': np.array([[-1., 0, 0]])})
    hull = np.array([[-.04, -.04, -.03], [.04, .04, .03]])
    plan = dict(finger_set='tripod', press=fingers)
    row = lambda held: dict(lift_m=.05 if held else .0, forces_used={f: 4. for f in fingers}, pre_touch=False,
                            success=held, hold_contact_frac={f: 1. if held else 0. for f in fingers},
                            first_loss=(None, None) if held else ('index', 'lost during lift'))
    import risk_mvp.frontend.harness as H
    outs = {}
    for name, held, tr in (('held', True, trace()), ('short', False, trace(.5)), ('rot', False, trace(rot_at=50)),
                           ('slide', False, trace(slide=.01))):
        r = row(held)
        d = D.analyse('obj', 0, r, plan, cap, tr, hull)
        outs[name] = d
    assert outs['short']['cause'] == 'force_short' and outs['short']['force_ratio']['thumb'] == .5
    assert outs['rot']['cause'] == 'rotated' and outs['rot']['motion']['lost_fingers'] == ['index']
    assert outs['slide']['cause'] == 'slid'
    assert outs['held']['opposition'] == 1. and abs(outs['held']['contact']['thumb']['height']-2*.05/.06+1) < 1e-3
    if H.outcome_of(row(True)) == 'held':
        assert outs['held']['cause'] == 'held'
    run = tmp_path/'k8'
    run.mkdir()
    (run/'diag.json').write_text(_json.dumps(dict(rows=list(outs.values()))))
    D.main(['report', '--out', str(tmp_path), f'k8={run}', f'k32={run}'])
    text = (tmp_path/'diag.md').read_text()
    assert '| obj |' in text and '加力前后' in text and (tmp_path/'contacts_obj.png').exists()


def test_kin_quality_scores_and_auc():
    """Task grasp-AC: an opposed side pinch through the centre lifts (lift_ratio 1, force closure); two fingers
    pressing down on the top cannot lift; auc counts held-above-dropped pairs."""
    from risk_mvp.frontend import kin
    g = np.stack(np.meshgrid(*[np.linspace(-.03, .03, 7)]*3), -1).reshape(-1, 3)
    obj = kin.ObjectHull(dict(center=[0, 0, .03], points=g))

    def c(p, n):
        return dict(point=p, normal_in=n)
    side = dict(thumb=c([.03, 0, .03], [-1, 0, 0]), index=c([-.03, .01, .03], [1, 0, 0]),
                middle=c([-.03, -.01, .03], [1, 0, 0]))
    q = kin.quality(side, obj)
    assert q['opposition'] == 1. and q['lift_ratio'] == pytest.approx(1., abs=1e-3) and q['eps'] > 0
    assert q['height_frac'] == pytest.approx(.5) and q['height_gap'] == 0.
    top = dict(thumb=c([0, 0, .06], [0, 0, -1]), index=c([.01, 0, .06], [0, 0, -1]))
    q = kin.quality(top, obj)
    assert q['lift_ratio'] <= 1e-6 and q['eps'] < 0 and q['opposition'] == -1.
    assert kin.quality(dict(index=side['index']), obj) is None
    assert kin.auc([3, 4], [1, 2]) == 1. and kin.auc([1], [1]) == .5 and kin.auc([], [1]) is None


def test_kin_quality_table(monkeypatch):
    """kin.quality_table: first attempts predicted ok, held vs dropped; pooled and within-object AUC, tertiles."""
    from risk_mvp.frontend import kin
    recs, obs = [], {}
    for o in ('a', 'b'):
        obs[o] = {}
        for e in range(8):
            held = e < 4
            recs.append(dict(object=o, layout=e, attempts=[dict(outcome='held' if held else 'lost_lift',
                                                                 plan=dict(score=(1. if held else 0.)+e*.01))]))
            obs[o][e] = None
    recs.append(dict(object='a', layout=99, attempts=[dict(outcome='table', plan=dict(score=0.))]))
    monkeypatch.setattr(kin, 'check', lambda ob, plan, hand=None: dict(
        predicted='ok', quality={k: plan['score'] for k in kin.QUALITY_KEYS}))
    g = kin.quality_table(recs, obs)
    assert g['n'] == 16 and g['held'] == 8
    s = g['summary']['opposition']
    assert s['auc_pooled'] == 1. and s['auc_within_objects'] == 1. and s['objects_within'] == 2
    assert [t['n'] for t in s['tertiles']] and s['tertiles'][-1]['held'] == 1.


def test_load_split_parts_and_report(tmp_path):
    """Task grasp-AD: contact forces on the object are split by hand part; the report gives the shares."""
    import json as _json
    from risk_mvp.frontend import load_split as S
    assert S.part_of('right_hand_ring_link2') == 'ring' and S.part_of('right_hand_link') == 'palm'
    assert S.part_of('right_hand_mid_link1') == 'proximal' and S.part_of('wrist_3_link') == 'arm'
    obj = 9
    part_idx = {1: S.PARTS.index('thumb'), 2: S.PARTS.index('palm'), 3: S.PARTS.index('ring')}
    a = np.array([[1, obj, 2, 3, 1]])
    b = np.array([[obj, 2, obj, obj, 5]])
    valid = np.array([[True, True, True, False, True]])
    f = np.array([[[3., 0, 0], [0, 0, -4.], [0, 0, 2.], [5., 0, 0], [9., 0, 0]]])
    mag, fz = S.split_forces(a, b, valid, f, obj, part_idx)
    k = S.PARTS.index
    assert mag[0, k('thumb')] == 3 and mag[0, k('palm')] == 6 and mag[0, k('ring')] == 0
    # force on the object: link_a == obj gives force_a itself (+(-4)), otherwise -force_a (-2)
    assert fz[0, k('palm')] == -6.
    zero = {p: 0. for p in S.PARTS}
    rows = [dict(object='o', layout=0, grasp='wrap', press=['thumb', 'index', 'middle'], outcome='held', weight_N=1.,
                 hold=dict(mag=dict(zero, thumb=1., index=1., palm=2.), fz=dict(zero, palm=1.))),
            dict(object='o', layout=1, grasp='tripod', press=['thumb', 'index', 'middle'], outcome='lost_hold',
                 close=dict(mag=dict(zero, thumb=1., ring=1.), fz=dict(zero, thumb=1.)))]
    (tmp_path/'load.json').write_text(_json.dumps(dict(policy='p.py', seed=7, hold_k=8, layouts=2, rows=rows)))
    S.main(['report', '--out', str(tmp_path)])
    text = (tmp_path/'load.md').read_text()
    assert '| wrap | 1 | 50% | 0% | 0% | 50% | 0% | 0% | 0% | 100% |' in text
    assert '| tripod | 1 | 50% | 50% |' in text and '中位数 50%' in text and '中位数 1.00' in text


def test_astra_baseline_force_choice_and_table(tmp_path, monkeypatch):
    """Task grasp-AE: Astra's force is the geometric middle of its range (2:1:1), constant; Astra's grasp is the
    vote-ranked library choice, turned with the layout; objects without a grasp count as failed."""
    from risk_mvp import episode as EP
    from risk_mvp.frontend import astra_baseline as AB
    f = AB.astra_forces(dict(safe_force_N=[8., 2.]))
    assert f['thumb'] == pytest.approx(4.) and f['index'] == f['middle'] == pytest.approx(2.)
    assert AB.ranked([['a', 'b', 'c'], ['b', 'a'], ['b']]) == ['b', 'a', 'c']
    monkeypatch.setattr(EP, 'Allocator', lambda *k, **kw: 'real')
    monkeypatch.setattr(EP, '_astra_baseline', False, raising=False)
    monkeypatch.setattr(EP, '_e2e_fixed', False, raising=False)
    from risk_mvp import collect as C
    monkeypatch.setattr(C, 'plan_object', lambda *k, **kw: ([dict(vlm_object=dict(safe_force_N=[1., 4.])),
                                                            dict(vlm_object=dict(safe_force_N=[9., 9.]))], []))
    seen = {}
    monkeypatch.setattr(EP, 'run_trial', lambda sc, snap, part, modes, *k, **kw: seen.setdefault('modes', modes))
    AB.install_rigid()
    C.plan_object()
    EP.run_trial(None, None, None, ['astra_force', 'fixed', 'astra_force', 'fixed'])
    m = seen['modes']
    assert m[1] == m[3] == 'fixed' and float(m[0].split(':')[1]) == pytest.approx(2.) and float(m[2].split(':')[1]) == pytest.approx(9.)
    sol = EP.Allocator(None, 3, mode=m[0]).solve()
    assert sol['finger_normal'] == pytest.approx(dict(thumb=2., index=1., middle=1.))
    assert EP.Allocator(None, 3, mode='risk') == 'real'
    obs = dict(points=CUBE, center=np.zeros(3))
    p0, p90 = AB.library_plan(obs, 'tripod_y0_t0_M', 90.), api.library_pose(obs, 'tripod', 90, 0, 'M')
    assert np.allclose(p0['offset'], p90['offset']) and np.allclose(p0['quat'], p90['quat'])
    rows = AB.rigid_rows(tmp_path/'none', ['x'], 6, 8)
    assert len(rows) == 48 and not any(r['success'] for r in rows)
    st = AB.stats(rows+[dict(object='y', grasp=0, success=True, broke=False, dropped=False)], 6)
    assert st['no_grasp'] == pytest.approx(48/49) and st['by_object']['y'] == 1.


def test_x5_review_damage_ranges():
    """Task grasp-AF: every one of the 48 objects gets its own damage range from the v8 review (old breads -> _rigid),
    and harness.layouts draws each layout's threshold inside it; nothing else of the layout changes."""
    from risk_mvp import objects as O
    from risk_mvp.frontend import x5
    rng = x5.review_damage()
    sp = x5.splits48()
    ids = sp['train']+sp['holdout']
    assert len(rng) == 48 and rng['new_14'] == (.5, 5.) and rng['012_strawberry'] == (3., 12.)
    cats, cat_of = dict(O.CATEGORIES), {o: O.CATALOG[o]['category'] for o in O.CATALOG}
    before = H.layouts('012_strawberry', 4, 7)
    try:
        x5.register(x5.review_masses())
        out = x5.set_damage(rng, ids)
        assert out['bread_kaiser_rigid'] == [3., 12.] and H.threshold_range('new_23') == (40., 120.)
        after = H.layouts('012_strawberry', 4, 7)
        assert all(3. <= l['threshold_N'] <= 12. for l in after)
        assert [l['yaw_deg'] for l in after] == [l['yaw_deg'] for l in before]
        with pytest.raises(SystemExit):
            x5.set_damage({}, ids)
    finally:
        O.CATEGORIES.clear(); O.CATEGORIES.update(cats)
        for o in list(O.CATALOG):
            if o in cat_of:
                O.CATALOG[o]['category'] = cat_of[o]
            else:
                O.CATALOG.pop(o)


def test_soft48_materials_split_and_outcome():
    """Task grasp-AG: the 12 deformable objects get E / nu / tau / mass / mu from the v9 review, 8 train + 4 test,
    and each grasp's outcome follows task W1 (pre-touch, then d > tau, then held)."""
    from risk_mvp.frontend import soft48 as S
    m = S.materials()
    sp = S.split()
    assert len(m) == 12 and sorted(m) == sorted(sp['train']+sp['test']) and len(sp['test']) == 4
    assert m['new_31']['E_Pa'] == 27e3 and m['new_31']['nu'] == .45 and m['new_31']['tau_pct'] == 5.
    assert m['bread_kaiser']['E_Pa'] == 1e5 and m['bread_kaiser']['tau_pct'] == 7.1
    e = dict(pre_touch=False, d_peak_pct=4., success=True)
    assert S.outcome(e, 5.) == 'ok' and S.outcome(dict(e, d_peak_pct=6.), 5.) == 'broke'
    assert S.outcome(dict(e, success=False), 5.) == 'dropped' and S.outcome(dict(e, pre_touch=True), 5.) == 'pre-touch'
    o = S.offsets('new_25', 7)
    assert len(o) == S.ENVS and o == S.offsets('new_25', 7) and o != S.offsets('new_25', 8)


def _render_box_depth(K, pos, R, res, box_lo, box_hi, table_z):
    """z-depth image (pixel centres) of an axis-aligned box on an infinite table, by ray casting."""
    w, h = res
    v, u = np.mgrid[0:h, 0:w]
    d = np.stack([(u+.5-K[0][2])/K[0][0], (v+.5-K[1][2])/K[1][1], np.ones_like(u, float)], -1)@np.asarray(R).T
    t_best = np.full((h, w), np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (table_z-pos[2])/d[..., 2]
        t_best = np.where(t > 0, t, np.inf)
        lo, hi = np.asarray(box_lo), np.asarray(box_hi)
        t1, t2 = (lo-pos)/d, (hi-pos)/d
        tn, tf = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        hit = (tn <= tf) & (tn > 0)
    t_best = np.where(hit & (tn < t_best), tn, t_best)
    return t_best  # z-depth = t, since the ray's optical z component is 1


def test_depth_obs_box_from_two_cameras():
    """depth_obs: two calibrated scene cameras see a box on the table; back-projection, table cut, crop, cluster and
    extrusion give its centre within a few mm and its height; a stray point is dropped."""
    from risk_mvp.frontend import depth_obs as D
    from risk_mvp.scene import OBJECT_XY, TABLE_TOP_Z
    vs = D.views()
    lo = np.array([OBJECT_XY[0]-.03, OBJECT_XY[1]-.02, TABLE_TOP_Z])
    hi = np.array([OBJECT_XY[0]+.03, OBJECT_XY[1]+.02, TABLE_TOP_Z+.06])
    clouds = []
    for c in D.CAMERAS:
        pos, R = D.cam_pose(vs[c])
        assert np.allclose(R.T@R, np.eye(3), atol=1e-9) and np.allclose(pos+R[:, 2], vs[c]['lookat_m'])
        dep = _render_box_depth(vs[c]['intrinsics'], pos, R, vs[c]['resolution'], lo, hi, TABLE_TOP_Z)
        clouds.append(D.backproject(dep, vs[c]['intrinsics'], pos, R, pixel_centre=.5))
    stray = np.array([[OBJECT_XY[0]+.12, OBJECT_XY[1]+.12, TABLE_TOP_Z+.05]])      # a lone point: not the cluster
    o, info = D.observe_depth(clouds+[stray], TABLE_TOP_Z+.004, np.asarray(OBJECT_XY))
    assert o is not None and info['points_object'] > 200
    assert abs(info['table_z_est']-TABLE_TOP_Z) < 1e-6
    assert np.linalg.norm(o['center']-(lo+hi)/2) < .006 and abs(o['height']-.06) < .003
    assert len(o['points']) <= 256 and np.all(np.ptp(o['points'], 0) < np.array([.07, .05, .065]))


def test_real_traj_speed_and_checks():
    """real_traj: arm speed per phase from 60 Hz targets; the plan is rejected unless held, IK ok, no early touch,
    no table push and slow enough; the hull of the observation is watertight."""
    from risk_mvp.frontend import real_traj as R
    T = np.zeros((7, 18))
    T[3:, 0] = np.arange(4)*.01                       # 0.6 rad/s on joint 0 from tick 3
    sp = R.arm_speed(T, [('start', 0), ('after_approach', 3)])
    assert sp['approach'] == pytest.approx(0.) and sp['rest'] == pytest.approx(.6)
    row = dict(ik_err_pre=.001, ik_err_align=.002, pre_touch=False, table_N_before_close=0.)
    assert all(R.checks(row, 'held', sp).values())
    assert not R.checks(dict(row, ik_err_align=.01), 'held', sp)['ik']
    assert not R.checks(row, 'lost_lift', sp)['held'] and not R.checks(row, 'held', {'x': 2.})['arm_speed']
    pts = np.random.default_rng(0).uniform(-.03, .03, (200, 3))
    assert R.hull_mesh(pts).is_watertight


def test_real_exec_forces_of_driver_fields():
    from risk_mvp.frontend import real_exec as X

    obs = {f'hand_tactile_sensor_{k}.calc_force.f{axis}': value
           for k in range(3) for axis, value in zip('xyz', (3., -4., 0.))}
    assert X.forces_of(obs) == dict(thumb=.5, index=.5, middle=.5)
    assert X.forces_of(obs, {'thumb': 2}) == dict(thumb=.5)
    del obs['hand_tactile_sensor_0.calc_force.fz']
    with pytest.raises(KeyError, match='fingertip force of thumb'):
        X.forces_of(obs)


def test_tactile_record_units():
    from risk_mvp.frontend.tactile_record import magnitudes_N

    raw = np.array([[[[3., -4., 0.]]]])
    calc = np.array([[[0., 60., -80.]]])
    fields = dict(raw_force=raw, calc_force=calc)
    for log in (fields, dict(fields, raw_force_N=raw/10, calc_force_N=calc/10)):
        grid, total = magnitudes_N(log)
        np.testing.assert_allclose(grid, .5)
        np.testing.assert_allclose(total, 10.)


def test_real_exec_ramp():
    from risk_mvp.frontend import real_exec as X
    q0, q1 = np.zeros(18), np.r_[np.full(6, .3), np.full(12, .5)]
    p = X.ramp(q0, q1, hz=15)
    assert np.allclose(p[-1], q1) and np.abs(np.diff(np.vstack([q0, p])[:, :6], axis=0)).max()*15 <= X.PREMOVE_RAD_S+1e-9
    velocity = np.abs(np.diff(np.vstack([q0, p])[:, 6:], axis=0))*15
    assert velocity.max() <= X.PREMOVE_HAND_RAD_S+1e-9


def test_real_exec_stops_before_disconnect(monkeypatch):
    from risk_mvp.frontend import real_exec as X

    events = []

    class Robot:
        def connect(self, calibrate):
            events.append('connect')

        def stop(self):
            events.append('stop')
            return True

        def disconnect(self):
            events.append('disconnect')

    monkeypatch.setattr(X, 'build_robot', lambda args: Robot())
    with pytest.raises(KeyboardInterrupt), X.connected_robot(None, lambda: None):
        raise KeyboardInterrupt
    assert events == ['connect', 'stop', 'disconnect']


def test_mesh_asset_apple_directory(tmp_path):
    from risk_mvp.frontend.mesh_asset import metric_scale, resolve_asset

    folder = tmp_path/'asset_apple'
    folder.mkdir()
    for name in ('apple.obj', 'apple.glb', 'apple_surface.ply'):
        (folder/name).write_text('fixture')
    (folder/'info.json').write_text('{"unit":"m"}')
    chosen = resolve_asset(folder)
    assert chosen == folder/'apple.obj'
    assert metric_scale(chosen) == 1.


class _FakeScene:
    """Object at the origin, upright; thumb at +x pressing in -x, index / middle at -x pressing in +x."""
    def __init__(self, E=2):
        self.E = E

    def object_pose(self):
        return np.zeros((self.E, 3)), np.tile(np.eye(3), (self.E, 1, 1))


def _contacts(E, fn, ft):
    pts = dict(thumb=(.03, 0, 0), index=(-.03, .01, 0), middle=(-.03, -.01, 0))
    nrm = dict(thumb=(-1., 0, 0), index=(1., 0, 0), middle=(1., 0, 0))
    return {f: dict(point=np.tile(pts[f], (E, 1)), normal=np.tile(nrm[f], (E, 1)), has=np.ones(E, bool),
                    fn=np.full(E, fn[f]), tangential=np.full(E, ft[f])) for f in pts}


def test_slip_reflex_allocates_and_lowers_friction_on_slip():
    """slip_reflex (task grasp-AI): after the close's ramp the allocator holds Astra's mass under the damage budget;
    on high friction use during the lift the slip mode lowers its friction estimate and grips harder, the plain mode
    does not; a correction the damage budget does not allow is refused and, slipping on, ends in 'abort'."""
    from risk_mvp.frontend import slip_reflex as S
    from risk_mvp.grasp.episode import RAMP_TICKS
    fingers = ('thumb', 'index', 'middle')
    hz = S.object_hazard([20., 60.])
    loops = {}
    for slip in (False, True):
        E = 2
        tg = {f: np.full(E, 2. if f == 'thumb' else 1.) for f in fingers}
        lp = S.FBLoop(_FakeScene(E), fingers, tg, .2, hz, slip=slip)
        att = np.zeros(E, int)
        quiet = _contacts(E, {f: 2. for f in fingers}, {f: .3 for f in fingers})
        for _ in range(RAMP_TICKS+S.PRELOAD_TICKS+5):
            lp.update(quiet, 'close', att)
        assert lp.alloc[0] is not None and lp.solves[0] > 0
        base = tg['thumb'][0]
        assert base >= .2*1.1*9.81/2/(S.MU_HAT/S.MIN_SAFETY)-1e-6     # the weight within the hard cone
        assert lp.alloc[0].K == 3 and min(tg[f][0] for f in fingers) >= S.MIN_N-1e-9   # a region per finger, floor
        slipping = _contacts(E, {f: 2. for f in fingers}, {f: 1.4 for f in fingers})    # r = 0.7
        for _ in range(3):
            lp.update(slipping, 'lift', att)
        loops[slip] = (lp, base, tg['thumb'][0])
    lp, base, now = loops[False]
    assert lp.k[0] == 1. and lp.corrections[0] == 0
    lp, base, now = loops[True]
    assert lp.k[0] < 1. and lp.corrections[0] >= 1 and now > base*1.2 and lp.abort[0] < 0
    # a fragile belief: the first correction already breaks the budget -> at limit, then abort
    E = 1
    tg = {f: np.full(E, 2. if f == 'thumb' else 1.) for f in fingers}
    lp = S.FBLoop(_FakeScene(E), fingers, tg, .2, S.object_hazard([.5, 1.5]), slip=True)
    quiet = _contacts(E, {f: 2. for f in fingers}, {f: .3 for f in fingers})
    for _ in range(RAMP_TICKS+S.PRELOAD_TICKS+5):
        lp.update(quiet, 'close', np.zeros(E, int))
    slipping = _contacts(E, {f: 2. for f in fingers}, {f: 1.4 for f in fingers})
    for _ in range(S.ABORT_TICKS+2):
        lp.update(slipping, 'lift', np.zeros(E, int))
    assert lp.at_limit[0] and lp.abort[0] > 0 and lp.aborted_first(0) and lp.summary(0)['abort']


def test_slip_reflex_per_finger_tighten():
    """moduleB_fb_finger (task grasp-AL): the allocator solves every tick; a slipping finger gets a lower bound
    TIGHTEN x its force in the allocator, which re-solves at once (the thumb opposite rises with it for balance);
    again only after the cooldown; a bound the damage budget does not allow is dropped (at limit, no abort)."""
    from risk_mvp.frontend import slip_reflex as S
    from risk_mvp.grasp.episode import RAMP_TICKS
    fingers = ('thumb', 'index', 'middle')

    def run(hz):
        E = 1
        tg = {f: np.full(E, 2. if f == 'thumb' else 1.) for f in fingers}
        lp = S.FBLoop(_FakeScene(E), fingers, tg, .2, hz, slip=False, finger=True)
        quiet = _contacts(E, {f: 2. for f in fingers}, {f: .3 for f in fingers})
        for _ in range(RAMP_TICKS+S.PRELOAD_TICKS+5):
            lp.update(quiet, 'close', np.zeros(E, int))
        n0 = lp.solves[0]
        lp.update(quiet, 'lift', np.zeros(E, int))
        assert lp.solves[0] == n0+1                                       # every tick
        before = {f: tg[f][0] for f in fingers}
        slip = _contacts(E, {f: 2. for f in fingers}, dict(thumb=.3, index=1.4, middle=.3))   # index r = 0.7
        lp.update(slip, 'lift', np.zeros(E, int))
        return lp, tg, before, slip
    lp, tg, before, slip = run(S.object_hazard([20., 60.]))
    assert lp.tightens[0] == 1 and lp.floor[0, 1] == pytest.approx(S.TIGHTEN*before['index'], rel=1e-3)
    assert lp.floor[0, 0] == 0 and lp.floor[0, 2] == 0
    assert tg['index'][0] >= S.TIGHTEN*before['index']-1e-3 and tg['thumb'][0] > before['thumb']*1.05
    for _ in range(S.TIGHTEN_COOLDOWN-1):
        lp.update(slip, 'lift', np.zeros(1, int))
    assert lp.tightens[0] == 1
    lp.update(slip, 'lift', np.zeros(1, int))
    assert lp.tightens[0] == 2
    sm = lp.summary(0)
    assert sm['mode'] == 'moduleB_fb_finger' and sm['tightens'] == 2 and sm['r_max_finger']['index'] == pytest.approx(.7)
    lp, tg, before, slip = run(S.object_hazard([.5, 1.5]))                 # fragile: no room to tighten
    assert lp.tightens[0] == 0 and lp.tighten_rejected[0] >= 1 and lp.at_limit[0] and lp.abort[0] < 0
    assert lp.floor[0].sum() == 0


def test_phone15_dev_view_hides_the_test_objects(monkeypatch):
    """phone15 dev (task grasp-AN): 'train' is the 12 training objects at seed 0; without FRONTEND_HOLDOUT=1 no other
    split can be chosen."""
    from risk_mvp.frontend import phone15 as P
    saved = dict(H.SPLITS), dict(H.SPLIT_SEED)
    monkeypatch.delenv('FRONTEND_HOLDOUT', raising=False)
    try:
        P.dev_view()
        assert list(H.SPLITS) == ['train'] and len(H.SPLITS['train']) == 12 and H.SPLIT_SEED['train'] == 0
        sp = json.loads(P.SPLIT_FILE.read_text())
        assert not set(H.SPLITS['train']) & {e['id'] for e in sp['test']}
    finally:
        H.SPLITS.clear(); H.SPLITS.update(saved[0]); H.SPLIT_SEED.clear(); H.SPLIT_SEED.update(saved[1])


def test_phone15_rates_split_drops():
    from risk_mvp.frontend import phone15 as P
    recs = [dict(final='held', attempts=[dict(lift_m=.05)]), dict(final='lost_hold', attempts=[dict(lift_m=.049)]),
            dict(final='lost_lift', attempts=[dict(lift_m=.01)]), dict(final='broke', attempts=[dict(lift_m=.05)])]
    r = P.rates(recs)
    assert r['dropped'] == pytest.approx(.5) and r['finger_off'] == pytest.approx(.25) and r['fell'] == pytest.approx(.25)


def test_slip_reflex_lift_profile_and_abort_outcome():
    from risk_mvp.frontend import slip_reflex as S
    a, b, c = S.LIFT_STAGES
    prof = [S.lift_profile(i) for i in range(1, a+b+c+1)]
    assert np.all(np.diff(prof) >= -1e-12) and prof[-1] == pytest.approx(1.)
    assert prof[a-1] == pytest.approx(S.LIFT_FRAC1) and prof[a+b-1] == pytest.approx(S.LIFT_FRAC1)
    S.install()
    assert 'moduleB_fb_slip' in H.HOLD_MODES and 'abort' in H.OUTCOMES
    row = dict(success=False, lift_m=.0, pre_touch=False, hold_contact_frac=dict(thumb=0.),
               first_loss=('thumb', 'lost during lift'), fb_abort=True)
    lost = H.outcome_of(dict(row, fb_abort=False))
    assert lost.startswith(('lost', 'no_lift')) and H.outcome_of(row) == 'abort'
    assert H.outcome_of(dict(row, broke=True)) == 'broke'


def test_phone15_manifest_and_frame():
    """phone15 (task grasp-AI): the 15 assigned phone objects of the 51-object manifest, each with a damage range;
    the GLB frame is chosen by the manifest's bbox (y up and millimetres are recognised)."""
    import trimesh
    from risk_mvp.frontend import phone15 as P
    objs = P.phone_objects()
    assert len(objs) == 15 and P.deformable_ids(objs) == set(P.SOFT_IDS)
    assert all(e['damage_N'] and e['mass_g'] > 0 for e in objs.values())
    assert objs['ph_mouthwash']['mass_g'] == pytest.approx(272.75)
    P.install()
    assert len(H.SPLITS['phone_train']) == 12 and len(H.SPLITS['phone_test']) == 3 and 'phone_test' in H.SCORED_BY_TASK
    box = trimesh.creation.box(extents=(58., 125., 40.))          # y up, mm
    scale, name, S, err, ok = P.choose_frame(box, [40., 58., 125.])
    assert ok and scale == .001 and name in ('rx+90', 'rx-90') and err < 1e-6
    scale, name, S, err, ok = P.choose_frame(trimesh.creation.box(extents=(.04, .058, .125)), [58., 40., 125.])
    assert ok and scale == 1. and name == 'identity'


def test_phone_replacements_outside_existing_split():
    from risk_mvp.frontend import phone15 as P
    # The 52-object release has 27 phone meshes. Keep the original 15-object split frozen.
    expected = {
        'ph_strawberry': ('012_strawberry', 15.66, False),
        'ph_mug': ('teacup', 367.6, False),
        'ph_pear': ('new_05', 299.39, False),
        'ph_biscuit_carton': ('new_09', 80.09, False),
        'ph_thin_plastic_cup': ('new_13', 11.44, True),
        'ph_icecream_cone': ('new_15', 6., False),
        'ph_shampoo_bottle': ('new_21', 96.3, False),
        'ph_cupcake': ('new_27', 64.85, True),
        'ph_stuffed_toy': ('new_28', 38.53, True),
        'ph_tofu': ('new_31', 66., True),
        'ph_aluminum_beverage_can': ('ext_007_empty_can', 347.25, False),
        'ph_spray_bottle': ('phone_spray_bottle', 52.5, False),
    }
    objs = P.install(include_unsplit=True)
    assigned = set(H.SPLITS['phone_train'] + H.SPLITS['phone_test'])
    assert assigned == set(P.phone_objects())
    assert len(assigned) == 15 and set(objs) - assigned == set(expected)
    for sid, (dataset_id, mass, deformable) in expected.items():
        e = objs[sid]
        assert e['dataset_id'] == dataset_id and e['deformable'] == deformable
        assert e['mass_g'] == pytest.approx(mass)
        assert P.resolve(e['glb']).read_bytes()[:4] == b'glTF'


def test_phone15_convert_rest_pose(tmp_path):
    """phone15.convert: the chosen frame, then the resting-pose rotation, bottom at z = 0."""
    import trimesh
    from risk_mvp.frontend import phone15 as P
    glb = tmp_path/'box.glb'
    trimesh.creation.box(extents=(.04, .125, .058)).export(glb)          # y up, metres
    r = P.convert('ph_test', glb, [40., 58., 125.], assets=tmp_path)
    assert r['size_ok'] and r['rotation'] in ('rx+90', 'rx-90') and np.allclose(sorted(r['extent_mm']), [40, 58, 125])
    tip = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])                  # lying down: height becomes 58 mm
    r2 = P.convert('ph_test', glb, [40., 58., 125.], assets=tmp_path, rest_R=tip)
    assert abs(r2['extent_mm'][2]-58.) < .5
    m = trimesh.load(r2['obj'], force='mesh')
    assert abs(m.bounds[0, 2]) < 1e-6


def test_phone15_crisp_crest_up_on_a_cube(tmp_path):
    """The crisp as on the real robot (user, 2026-12-20): crest up (rim down), on a fixed 5 cm cube (a box stand)."""
    import trimesh
    from risk_mvp import objects as O
    from risk_mvp.frontend import phone15 as P
    sph = trimesh.creation.icosphere(subdivisions=4, radius=.035)
    keep = np.all(sph.vertices[sph.faces][:, :, 2] > .022, axis=1)
    dome = sph.submesh([np.flatnonzero(keep)], append=True)              # a cap, rim down (curved side up)
    assert P.rim_up(dome.vertices) < 0
    ext = (dome.bounds[1]-dome.bounds[0])*1000
    flips = []
    for deg in (90, -90):                       # y up either way: the bbox alone cannot tell up from down
        glb = tmp_path/f'cap{deg}.glb'
        trimesh.Scene(dome.copy().apply_transform(P._rx(deg))).export(glb)
        r = P.convert('ph_crisps', glb, list(ext), assets=tmp_path)
        m = trimesh.load(r['obj'], force='mesh')
        assert r['size_ok'] and P.rim_up(m.vertices) < 0 and abs(m.bounds[0, 2]) < 1e-6
        flips.append(r['rotation'].endswith('+flip'))
    assert sorted(flips) == [False, True]
    P.install()
    st = O.CATALOG['ph_crisps']['stand']
    assert st['box'] and st['lift'] == pytest.approx(.05) and st['posts'] == [(0., 0., .05, .025)]


def test_phone15_signals_pack(tmp_path):
    """phone15 signals: --trace pickles + outcomes -> one padded signals.npz."""
    import pickle
    from risk_mvp.frontend import phone15 as P
    (tmp_path/'traces').mkdir()
    def tr(n, k):
        return dict(finger_set='tripod', fingers=['thumb', 'index', 'middle'][:k], phase=np.array(['close']*2+['lift']*(n-2)),
                    rel_pos=np.zeros((n, 3)), rel_R=np.tile(np.eye(3), (n, 1, 1)), fn=np.ones((n, k)),
                    ft=np.full((n, k), .2), has=np.ones((n, k), bool))
    with open(tmp_path/'traces'/'ph_a.pkl', 'wb') as f:
        pickle.dump({0: tr(5, 3), 1: None, 2: tr(3, 2)}, f)
    recs = [dict(object='ph_a', layout=i, final=o) for i, o in enumerate(('held', 'table', 'lost_lift'))]
    (tmp_path/'results.json').write_text(json.dumps(dict(records=recs)))
    P.main(['signals', '--run', str(tmp_path)])
    d = np.load(tmp_path/'signals.npz')
    assert list(d['final']) == ['held', 'lost_lift'] and d['fn'].shape == (2, 5, 3)
    assert d['phase'][1, 3] == -1 and np.isnan(d['fn'][1, 0, 2]) and d['phase'][0, 2] == 1


def test_slip_reflex_two_finger_grip_close_and_floor():
    """Task censor-C fixes: a two-finger pinch off the COM is feasible once the gravity torque about the grip line
    is left to the pads; the close starts at the belief's safe force; the floor is never above it."""
    from risk_mvp.allocator import Allocator, Contacts, gravity_wrench
    from risk_mvp.frontend import slip_reflex as S
    pos = np.array([[.03, .02, 0.], [-.03, .02, 0.]])
    nrm = np.array([[-1., 0, 0], [1., 0, 0]])
    hz = np.repeat(S.object_hazard([20., 60.])[:1], 2, 0)

    def feasible(com):
        a = Allocator(Contacts(pos, nrm, np.arange(2), ['thumb', 'index']), 2, mode='risk')
        rep = a.solve(w_ext=gravity_wrench(.1, np.eye(3), com=com), mu=S.MU_HAT/S.MIN_SAFETY, fmax=S.FMAX_N,
                      margin=S.MARGIN_N, safety=max(1., S.SAFETY/S.MIN_SAFETY), hazard=hz, eps=S.EPS)
        return rep['feasible']
    assert not feasible(np.zeros(3))
    c = S.grip_com(pos, np.zeros(3))
    assert np.allclose(c, [0., .02, 0.]) and feasible(c)
    fragile = S.object_hazard([.2, 1.])
    f = S.safe_force(fragile[0], 2)
    assert 0 < f < .3
    assert 1-np.exp(-2*np.interp(f, __import__('risk_mvp.allocator', fromlist=['GRID_N']).GRID_N, fragile[0])) \
        == pytest.approx(S.EPS, rel=.05)
    assert S.safe_force(S.object_hazard([40., 120.])[0], 2) > 5
    fingers = ('thumb', 'index')
    tg = {fi: np.full(1, 2.) for fi in fingers}
    lp = S.FBLoop(_FakeScene(1), fingers, tg, .002, fragile, slip=False)
    assert tg['thumb'][0] == pytest.approx(f) and np.all(lp.min_n <= f+1e-9)
    tg2 = {fi: np.full(1, 2.) for fi in fingers}
    S.FBLoop(_FakeScene(1), fingers, tg2, .2, S.object_hazard([20., 60.]), slip=False)
    assert tg2['thumb'][0] == 2.


def test_slip_reflex_tac_modes():
    """moduleB_fb_tac / tacdex (user, 2026-12-21): the real robot's rules (cone MU_HAT x (1 - SLIP_RESERVE), damage as a
    cost: no hard budget) and a TacDexGrasp-style bound normal >= measured tangential / TAC_RATIO every tick; tacdex has
    no damage term (a fragile belief does not lower its forces) and keeps the plan's close forces."""
    from risk_mvp.frontend import slip_reflex as S
    from risk_mvp.grasp.episode import RAMP_TICKS
    fingers = ('thumb', 'index', 'middle')
    assert S.TAC_RATIO == pytest.approx(.4)

    def run(mode, hz, mass=.2):
        E = 1
        tg = {f: np.full(E, 2. if f == 'thumb' else 1.) for f in fingers}
        lp = S.FBLoop(_FakeScene(E), fingers, tg, mass, hz, slip=False, tac=mode)
        start = {f: tg[f][0] for f in fingers}
        quiet = _contacts(E, {f: 2. for f in fingers}, {f: .1 for f in fingers})
        for _ in range(RAMP_TICKS+S.PRELOAD_TICKS+5):
            lp.update(quiet, 'close', np.zeros(E, int))
        return lp, tg, start
    lp, tg, _ = run('moduleB_fb_tac', S.object_hazard([20., 60.]))
    assert lp.alloc[0].mode == 'risk_penalty' and lp.solves[0] > 0
    base = {f: tg[f][0] for f in fingers}
    load = _contacts(1, {f: 2. for f in fingers}, dict(thumb=.2, index=1.6, middle=.2))   # index tangential 1.6 N
    for _ in range(S.PRELOAD_TICKS+2):
        lp.update(load, 'lift', np.zeros(1, int))
    assert lp.floor[0, 1] == pytest.approx(1.6/S.TAC_RATIO)
    assert tg['index'][0] >= 1.6/S.TAC_RATIO-1e-3 and tg['thumb'][0] > base['thumb']
    sm = lp.summary(0)
    assert sm['mode'] == 'moduleB_fb_tac' and sm['tac_floor_max']['index'] == pytest.approx(4.) and sm['abort'] is False
    # the window: the bound falls TAC_WINDOW ticks after the load does
    quiet = _contacts(1, {f: 2. for f in fingers}, {f: .1 for f in fingers})
    for _ in range(S.TAC_WINDOW):
        lp.update(quiet, 'hold', np.zeros(1, int))
    assert lp.floor[0, 1] == pytest.approx(.1/S.TAC_RATIO)
    # a fragile belief: ours stays far lower than tacdex, which ignores it (and keeps the plan's close forces)
    fragile = S.object_hazard([.5, 1.5])
    ours, tg_o, start_o = run('moduleB_fb_tac', fragile, mass=.01)
    tac, tg_t, start_t = run('tacdex', fragile, mass=.01)
    assert start_o['thumb'] < 2. and start_t['thumb'] == 2. and tac.alloc[0].mode == 'tactile'
    assert tac.summary(0)['damage_prob_bound'] is not None
    assert all(tg_o[f][0] <= tg_t[f][0]+1e-6 for f in fingers)


def test_slip_reflex_belief_quantile_modes():
    """moduleB_fb_q / _q_slip (task censor-G): the allocator ('risk_penalty', real robot's rules) with lower bounds at
    the belief's 10 % quantile x the plan's ratio and a cap at its 20 % quantile; the slip mode raises the bounds
    x SLIP_STEP after SLIP_MM of slip of the touched points in the wrist frame, at most to the cap."""
    from risk_mvp.frontend import slip_reflex as S
    from risk_mvp.grasp.episode import RAMP_TICKS

    class Sc(_FakeScene):
        dx = 0.

        def object_pose(self):
            c = np.zeros((self.E, 3))
            c[:, 2] = self.dx                       # the object moves down relative to the wrist
            return c, np.tile(np.eye(3), (self.E, 1, 1))

        def wrist_pose(self):
            return np.zeros((self.E, 3)), np.tile([1., 0, 0, 0], (self.E, 1))
    fingers = ('thumb', 'index', 'middle')
    props = dict(safe_force_N=[10., 10.], sigma_log=.5, mass_kg=.2)
    lo, hi = S.belief_quantile([10, 10], .5, .1), S.belief_quantile([10, 10], .5, .2)
    assert lo == pytest.approx(10*np.exp(-.5*1.28155), rel=1e-4) and hi > lo
    out = {}
    for mode in S.Q_MODES:
        sc = Sc(1)
        tg = {f: np.full(1, 2. if f == 'thumb' else 1.) for f in fingers}
        lp = S.FBLoop(sc, fingers, tg, .2, S.object_hazard(props['safe_force_N'], sigma=.5), slip=False, q=mode,
                      props=props)
        assert tg['thumb'][0] == pytest.approx(lo) and tg['index'][0] == pytest.approx(lo/2)   # the close
        quiet = _contacts(1, {f: 2. for f in fingers}, {f: .1 for f in fingers})
        for _ in range(RAMP_TICKS+S.PRELOAD_TICKS+5):
            lp.update(quiet, 'close', np.zeros(1, int))
        assert lp.alloc[0].mode == 'risk_penalty'
        assert lo-1e-3 <= tg['thumb'][0] <= hi+1e-3 and tg['index'][0] >= lo/2-1e-3
        lp.update(quiet, 'lift', np.zeros(1, int))                    # the reference
        sc.dx = -.003
        lp.update(quiet, 'lift', np.zeros(1, int))                    # 3 mm of slip
        out[mode] = lp.summary(0)
    q, qs = out['moduleB_fb_q'], out['moduleB_fb_q_slip']
    assert q['mode'] == 'moduleB_fb_q' and q['slip_tightens'] == 0 and q['slip_max_mm'] == pytest.approx(3., abs=1e-3) and q['q_hi_N'] == pytest.approx(hi, abs=1e-3)
    assert qs['slip_tightens'] == 1 and qs['slip_scale'] == pytest.approx(S.SLIP_STEP)
    assert qs['slip_max_mm'] == pytest.approx(3., abs=1e-3)
    old = S.Q_CAP                                           # task censor-H: the cap quantile is a setting
    try:
        S.Q_CAP = .5
        tg = {f: np.full(1, 2. if f == 'thumb' else 1.) for f in fingers}
        lp = S.FBLoop(Sc(1), fingers, tg, .2, S.object_hazard([10, 10], sigma=.5), slip=False, q='moduleB_fb_q',
                      props=props)
        assert lp.q_hi == pytest.approx(10.) and lp.q_lo == pytest.approx(lo)
    finally:
        S.Q_CAP = old


def test_tacdexgrasp_baseline():
    """TacDexGrasp (arXiv 2603.07040) as the paper describes it: PoseCoder's close forces in the close; in the transport, 30 Hz
    estimates (mu: max window of mean |f_t| / f_n, eq. 6; G: mean window of the summed contact forces, eq. 7, both
    starting at 0.4 / 20 g) and the SOCP of eqs. 1-5 (force balance, friction cones at mu, normal >= |f_t| / mu)."""
    from risk_mvp.frontend import tacdexgrasp as T

    class Sc(_FakeScene):
        def wrist_pose(self):
            return np.zeros((self.E, 3)), np.tile([1., 0, 0, 0], (self.E, 1))
    fingers = ('thumb', 'index', 'middle')
    tg = {f: np.full(1, 2.) for f in fingers}
    lp = T.TDGLoop(Sc(1), fingers, tg)
    c = _contacts(1, {f: 1. for f in fingers}, {f: .1 for f in fingers})
    for _ in range(5):
        lp.update(c, 'close', np.zeros(1, int))
    assert lp.solves[0] == 0 and all(tg[f][0] == 2. for f in fingers)   # the close: PoseCoder's forces
    # a 0.3 kg object held by friction: each finger carries ~1 N upward (tangential), squeezing 2 N
    m, n = .3, {'thumb': np.array([-1., 0, 0]), 'index': np.array([1., 0, 0]), 'middle': np.array([1., 0, 0])}
    up = dict(thumb=m*T.G/2, index=m*T.G/4, middle=m*T.G/4)
    sq = dict(thumb=2., index=1., middle=1.)
    for f in fingers:
        c[f]['fn'][:] = sq[f]
        c[f]['tangential'][:] = up[f]
        c[f]['force'] = (n[f]*sq[f]+np.array([0, 0, up[f]]))[None]
    for _ in range(2*T.WINDOW+2):
        lp.update(c, 'lift', np.zeros(1, int))
    sm = lp.summary(0)
    mu_obs = np.mean([up[f]/sq[f] for f in fingers])
    assert sm['mu_tilde_final'] == pytest.approx(mu_obs, abs=1e-3)
    assert sm['G_tilde_final_N'] == pytest.approx(m*T.G, rel=1e-3)
    for f in fingers:                                        # eq. 5: normal >= measured tangential / mu
        assert tg[f][0] >= up[f]/mu_obs-1e-3 and tg[f][0] <= T.GAMMA_UP
    assert sm['eq_residual_max_N'] < .1 and sm['mode'] == 'tacdexgrasp' and sm['solves'] > 0
    # 30 Hz: one solve every second 60 Hz tick
    assert sm['solves'] == (2*T.WINDOW+2+1)//2
