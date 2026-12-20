from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import real_ac as ac


def test_position_only_without_force_fields(monkeypatch):
    robot = Mock()
    robot.get_observation.return_value = dict.fromkeys(ac.R.ACTION_NAMES, 0.)
    monkeypatch.setattr(ac.R, 'forces_of', lambda *_: pytest.fail('force feedback used'))
    monkeypatch.setattr(ac.Arm, 'path', lambda *_: np.zeros((2, 6)))
    poll = Mock(return_value=False)
    plan = dict(approach=[0, 0, .12], opened=np.zeros(12), closed=np.full(12, .5),
                risk=None, forces={}, pose_only=True)
    assert ac.execute(robot, poll, plan, 15)
    poll.assert_any_call(confirm=True)
    commands = [c.args[0]['joint_4.pos'] for c in robot.hand.send_action.call_args_list]
    assert max(commands) == .5 and commands[-1] == 0


@pytest.mark.parametrize('kwargs', [{'force_scale': 1.}, {'risk_args': object()}])
def test_position_only_excludes_force_options(kwargs):
    with pytest.raises(ValueError, match='force targets'):
        ac.plan(None, pose_only=True, **kwargs)
