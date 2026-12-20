from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import real_ac as ac
from risk_mvp.frontend.tactile_record import force_comparison


@pytest.mark.parametrize('delay', [.006, .026])
def test_hand_rate_and_deadlines(monkeypatch, delay):
    now = 0.
    reads, hands, arms = [], [], []
    rec = SimpleNamespace(phase='start')
    robot = Mock()

    def poll(seconds=0., **keys):
        nonlocal now
        assert not keys.get("confirm"), "XYZ delta should have triggered automatic lift"
        now += seconds
        return False

    def observe(robot):
        reads.append((rec.phase, now))
        poll(delay)
        obs = dict.fromkeys(ac.R.ACTION_NAMES, 0.)
        for idx in range(3):
            for axis in 'xyz':
                obs[f'hand_tactile_sensor_{idx}.calc_force.f{axis}'] = (
                    10 if axis == 'x' else
                    12 if rec.phase == 'close' and len(hands) >= 10 and axis == 'z' else 0)
        return obs

    def hand(action):
        if rec.phase == 'close':
            hands.append((now, action['joint_4.pos']))

    rec.observe = observe
    robot.hand.send_action.side_effect = hand
    robot.arm.send_action.side_effect = lambda _: arms.append((rec.phase, now))
    monkeypatch.setattr(ac, 'time', SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(ac.Arm, 'path', lambda *_: np.zeros((16, 6)))
    p = dict(approach=[0, 0, .12], opened=np.zeros(12), closed=np.full(12, .5),
             risk=None, forces=dict.fromkeys(ac.R.SENSOR, 1.))
    assert ac.execute(robot, poll, p, 15, rec)
    assert len(hands) == 10 and not any(stage == 'close' for stage, _ in arms)
    np.testing.assert_allclose(np.diff(np.array(hands)[:, 0]), max(.02, delay))
    np.testing.assert_allclose(np.array(hands)[:, 1], np.arange(1, 11)*.008)
    assert len([s for s, _ in arms if s == 'descend']) == 15
    if delay < .02:
        assert len([s for s, _ in reads if s == 'descend']) == 50
        np.testing.assert_allclose(np.diff([t for s,t in arms if s=='descend']), 1/15)


def test_comparison_keeps_normal_separate_and_tares_vectors():
    alloc = dict(fingers=['thumb'], allocation=dict(f=[[3, 4, 0]], finger_normal=dict(thumb=3)))
    forces = np.array([[[1,0,0]], [[1,4,0]], [[1,6,0]]])
    row = force_comparison(alloc, ['close','hold','hold'], forces)['thumb']
    assert row == dict(planned_normal_N=3, planned_norm_N=5,
                       measured_mean_norm_N=dict(lift=None, hold=5))


def test_real_threshold_floor():
    from risk_mvp.frontend.xhand_units import closure_threshold_N
    assert [closure_threshold_N(x) for x in (0, .0061, .1, 2.3)] == [.1, .1, .1, 2.3]
    for x in (-1., np.nan, np.inf):
        with pytest.raises(ValueError):
            closure_threshold_N(x)
