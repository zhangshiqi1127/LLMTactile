from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from risk_mvp.frontend.real_ac import zero_tactile_on_start


@pytest.mark.parametrize('failed', [None, 0x12])
def test_zero_once_per_board(failed):
    device = Mock()
    device.reset_sensor.side_effect = lambda hand, sensor: SimpleNamespace(
        error_code=int(sensor == failed), error_message='board error')
    robot = SimpleNamespace(hand=SimpleNamespace(_device=device, _hand_id=7))
    if failed:
        with pytest.raises(RuntimeError, match='0x12.*board error'):
            zero_tactile_on_start(robot, Mock())
    else:
        zero_tactile_on_start(robot, Mock())
    assert device.mock_calls == [call.reset_sensor(7, sensor) for sensor in range(0x11, 0x16)]


def test_zero_interrupt():
    robot = Mock()
    with pytest.raises(KeyboardInterrupt):
        zero_tactile_on_start(robot, Mock(side_effect=KeyboardInterrupt))
    robot.hand._device.reset_sensor.assert_not_called()
