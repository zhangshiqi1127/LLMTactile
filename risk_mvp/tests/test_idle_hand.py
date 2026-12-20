from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from risk_mvp.frontend import real_exec as R
from risk_mvp.frontend.robot_home import return_home


def test_home_uses_configured_hand_without_index_override():
    hand = np.deg2rad([0, 80.66, 33.2, 0, 5.11, 5, 6.53, 5, 6.76, 5, 10.13, 5])
    actual = np.r_[np.zeros(6), hand]
    actual[6+3] = np.deg2rad(2)
    robot = Mock()
    robot.arm.config.home_position = np.zeros(6)
    robot.hand.config.home_position_rad = tuple(hand)
    robot.get_observation.return_value = dict(zip(R.ACTION_NAMES, actual))
    return_home(robot, lambda *args: None, 15, SimpleNamespace(fk=lambda q: np.eye(4)))
    assert robot.hand.send_action.call_args.args[0] == {
        f'joint_{i}.pos': angle for i, angle in enumerate(hand)}


def test_arm_only_no_hand_interface():
    state = {f'joint_{j}.pos': .04 for j in range(6)}
    robot = SimpleNamespace(config=SimpleNamespace(home_position=np.zeros(6)),
                            get_observation=lambda: state, send_action=state.update)
    return_home(robot, lambda *args: None, 15, SimpleNamespace(fk=lambda q: np.eye(4), ik=lambda pos, rot, q: q), arm_only=True)
    assert state == {f'joint_{j}.pos': 0. for j in range(6)}


def test_hand_offset_does_not_block_home_or_resend():
    hand = np.deg2rad([0, 80.66, 33.2, 0, 5.11, 5, 6.53, 5, 6.76, 5, 10.13, 5])
    robot = Mock()
    robot.arm.config.home_position = np.zeros(6)
    robot.hand.config.home_position_rad = tuple(hand)
    actual = np.r_[np.zeros(6), hand]
    robot.get_observation.side_effect = lambda: dict(zip(R.ACTION_NAMES, actual))
    arm = SimpleNamespace(fk=lambda q: np.eye(4))
    actual[11] -= .086
    return_home(robot, lambda *args: None, 15, arm)
    assert robot.hand.send_action.call_count == robot.arm.send_action.call_count
    assert robot.hand.send_action.call_args.args[0]['joint_5.pos'] == hand[5]
