from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest

from risk_mvp.frontend import real_ac as ac


def test_subcount_no_commands():
    robot = Mock()
    with pytest.raises(SystemExit, match='0.1 N'):
        ac.execute(robot, Mock(), dict(risk={'strength':'fragile'},
                   forces=dict(thumb=.01565,index=.00978,middle=.00440)), 15)
    assert not robot.mock_calls


@pytest.mark.parametrize('event', ['single_contact','manual_lift','persistent','sustained','recovery','staggered','invalid_feedback','settle','travel_limit'])
def test_risk_closure(tmp_path, monkeypatch, event):
    now = 0.
    waits = []
    def poll(seconds=0., **kw):
        nonlocal now
        now += seconds
        assert now < 60
        if event == 'persistent' and kw.get('watch_enter') and phases.count('close') >= 40:
            return True
        if kw.get('watch_lift'):
            if event == 'single_contact':
                return 'lift' if phases.count('close') == 3 else True
            if event == 'manual_lift':
                return 'lift'
            if event in ('sustained', 'recovery'):
                return 'close'
            return
        if kw.get('watch_close'):
            waits.append(now)
            if len(waits) == 2:
                return 'close'
            if now - waits[0] > 16:
                return True
        assert not kw.get('watch_enter') or rec.phase == 'close'

    rec = SimpleNamespace(phase='start', rows=[])
    robot = Mock()
    phases = []
    def observe(robot):
        phases.append(rec.phase)
        trigger = rec.phase == 'close' and phases.count('close') >= 3
        trace = dict(read_count=1,error_code=0,trace_error='',hand_fallback=False,
                     composite_fallback=trigger and event=='invalid_feedback',
                     board=np.zeros((12,5)),sdk=np.zeros((5,121,3)))
        rec.rows.append((now, rec.phase, None, trace))
        obs = dict.fromkeys(ac.R.ACTION_NAMES,0.)
        for i in range(3):
            for axis in 'xyz':
                count = {'single_contact':7*int(i==0),'manual_lift':2,'persistent':2,'staggered':int(phases.count('close') >= 3+3*i),'settle':1}.get(event,0)
                if event == 'sustained':
                    frame = phases.count('close')
                    count = 2*int(i == 0 and 40 <= frame < 70) + int(frame >= 70)
                if event == 'recovery':
                    frame = phases.count('close')
                    count = int(frame >= 6 or (i == 0 and frame >= 3))
                    if frame == 4 and i == 0:
                        count = 2
                obs[f'hand_tactile_sensor_{i}.calc_force.f{axis}'] = count if trigger and axis=='z' else 0
        return obs
    rec.observe = observe
    monkeypatch.setattr(ac,'time',SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(ac.Arm,'path',lambda *_: np.zeros((2,6)))
    cmd = []
    joints = []
    def send(action):
        cmd.append((rec.phase,action['joint_4.pos']))
        if rec.phase == 'close':
            joints.append([action[f'joint_{i}.pos'] for i in (1,4,6)])
    robot.hand.send_action.side_effect = send
    p = dict(approach=[0,0,.12],opened=np.zeros(12),closed=np.full(12,.01),
             risk=dict(directory=str(tmp_path)),forces=dict.fromkeys(ac.R.SENSOR,.1))
    if event == 'single_contact':
        p['risk']['target_source'] = 'cupcake_box_fixed'
    if event in ('travel_limit', 'staggered'):
        p['contact_pose'] = np.full(12, .0032)
    if event == 'sustained':
        p['closed'] = np.full(12, .1)
    assert ac.execute(robot,poll,p,15,rec) == (event in ('settle', 'staggered', 'recovery', 'sustained', 'manual_lift', 'single_contact'))
    assert ('lift' in phases) == (event in ('settle', 'staggered', 'recovery', 'sustained', 'manual_lift', 'single_contact'))
    assert 'confirm' not in phases
    assert cmd[-1][1] == 0
    assert max(q for phase,q in cmd if phase=='close') <= p['closed'][4]
    if event == 'travel_limit':
        angles = [q for phase,q in cmd if phase=='close']
        np.testing.assert_allclose(angles[:3], [.0016, .0032, .0036])
        assert angles[-1] == pytest.approx(.01)
    if event == 'sustained':
        assert len(joints) == 38  # frames 2 through 39 only
        assert phases.count('close') == 79
    elif event in ('manual_lift', 'single_contact'):
        import json
        feedback = json.loads((tmp_path/'feedback.json').read_text())
        assert feedback['manual_overload_lift'] and not feedback['automatic']
        assert 'place' in phases
    elif event == 'persistent':
        assert len(joints) == 1
        assert 'cancelled' in (tmp_path/'feedback.json').read_text()
    elif event == 'recovery':
        assert len(joints) == 3  # no command during frame 4
        assert joints[2][0] == joints[1][0]
        assert joints[2][1] > joints[1][1]
        assert phases.count('close') == 15
    elif event=='staggered':
        assert phases.count('close') == 18
        angles = [q for phase,q in cmd if phase=='close']
        assert angles[-1] > .0016
        assert angles[-1] == angles[-2]
    elif event=='settle':
        assert phases.count('close') == 12
    elif event == 'travel_limit':
        assert waits[-1] - waits[0] > 16
        assert 'cancelled' in (tmp_path/'feedback.json').read_text()
    else:
        assert event in (tmp_path/'feedback.json').read_text()


def test_thumb_first_then_overload():
    targets = dict.fromkeys(ac.FINGER_JOINTS, .1)
    readings = dict(thumb=.1, index=0., middle=0.)
    limit = np.r_[np.ones(8), np.zeros(4)]
    state, h = ac.risk_step(np.zeros(12), limit, targets, readings, .02)
    assert state == 'advance'
    np.testing.assert_allclose(h, np.r_[np.zeros(3), np.full(5, .0004), np.zeros(4)])
    readings['thumb'] = .2
    state, goal = ac.risk_step(h, limit, targets, readings, .02)
    assert state == 'overload'
    np.testing.assert_array_equal(goal, h)


@pytest.mark.parametrize('peak', [.1, .141421, .173205, .316228, .374166, .6, .61])
def test_cup_tolerance(peak):
    targets = dict.fromkeys(ac.FINGER_JOINTS, .1)
    readings = dict(thumb=peak, index=0., middle=.141421)
    h = np.full(12, .3)
    limit = h.copy()
    limit[:8] += .01
    tol = ac.CUP_TOLERANCE_N
    state, goal = ac.risk_step(h, limit, targets, readings, .02, tolerance=tol)
    if peak > .6:
        assert state == 'overload'
        np.testing.assert_array_equal(goal, h)
    else:
        assert state == 'advance'
        assert np.all(goal[3:6] > h[3:6])
        np.testing.assert_array_equal(goal[:3], h[:3])
        np.testing.assert_array_equal(goal[6:], h[6:])
        readings['index'] = .1
        assert ac.risk_step(h, limit, targets, readings, .02, tolerance=tol)[0] == 'settle'


def test_apple_middle_above_target_without_thumb_contact():
    targets = dict(thumb=3.12377231, index=1.07542536, middle=1.79013282)
    readings = dict(thumb=0., index=.96953597, middle=1.82756669)
    h = np.zeros(12)
    limit = np.r_[np.ones(8), np.zeros(4)]
    state, goal = ac.risk_step(h, limit, targets, readings, .02, independent=True)
    assert state == 'advance'
    assert np.all(goal[:6] > 0)
    np.testing.assert_array_equal(goal[6:], h[6:])
    readings['index'] = 1.1
    assert ac.risk_step(h, limit, targets, readings, .02, independent=True)[0] == 'advance'
    readings['thumb'] = 3.1
    assert ac.risk_step(h, limit, targets, readings, .02, independent=True)[0] == 'settle'
