import csv
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from risk_mvp.frontend import tactile_record as record
from risk_mvp.frontend.xhand_diagnostics import read_observation, report


class Hand:
    def __init__(self):
        force = NS(fx=0, fy=0, fz=124)
        self.sensor = NS(calc_force=force, raw_force=[NS(fx=0, fy=0, fz=1)]*120)
        self.error = NS(error_code=0, error_message='')
        joint = NS(id=2, sensor_id=1, commboard_err=0, jonitboard_err=0, tipboard_err=0)
        self.packet = NS(sensor_data=[self.sensor]*5, finger_state=[joint]*12)
        self._device = Mock()
        self._device.read_state.return_value = self.error, self.packet

    def _fallback_hand_state(self):
        return self.last

    def get_observation(self):
        error, state = self._device.read_state(0, True)
        if error.error_code == 9:
            return self._fallback_hand_state()
        self.last = {f'hand_tactile_sensor_{i}.{field}.{axis}': getattr(v, axis)
                     for i, s in enumerate(state.sensor_data)
                     for field, v in [('calc_force', s.calc_force)]+list(
                         (f'raw_force_{k}', raw) for k, raw in enumerate(s.raw_force))
                     for axis in record.AXES}
        return self.last


def test_record_same_packet_and_fallback(tmp_path, monkeypatch):
    hand = Hand()
    device = hand._device
    robot = NS(hand=hand, get_observation=lambda: hand.get_observation())
    rec = record.Recorder()
    rec.out = tmp_path
    rec.observe(robot)
    hand.error.error_code = 1
    hand.error.error_message = 'Communication data CRC error'
    hand.sensor.calc_force.fz = 3
    hand.packet.finger_state[0].tipboard_err = 5
    rec.observe(robot)
    hand.sensor.calc_force.fz = 120
    hand.error.error_code = 9
    rec.observe(robot)
    assert device.read_state.call_count == 3
    assert hand._device is device and 'get_observation' not in vars(hand)
    monkeypatch.setattr(record.subprocess, 'run', Mock())
    rec.save()
    with np.load(tmp_path/'tactile.npz', allow_pickle=False) as z:
        assert z['sdk'][:, 2, 0, 2].tolist() == [124, 3, 120]
        assert z['error_code'].tolist() == [0, 1, 9]
        assert z['hand_fallback'].tolist() == [False, False, True]
        assert z['read_count'].tolist() == [1]*3
        assert np.allclose(z['observed_N'][:, 2], [12.4, .3, .3])
        assert np.allclose(z['raw_force'], z['sdk'][:, :, 1:])
    with (tmp_path/'diagnostics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[2]['flags'] == ''
    assert rows[7]['flags'] == 'sdk_error|board_error|force_drop_array_loaded'
    assert 'hand_fallback|calc_mismatch' in rows[12]['flags']


def test_exception_restores_hand():
    hand = Hand()
    device = hand._device
    device.read_state.side_effect = OSError('read failed')
    robot = NS(hand=hand, get_observation=lambda: hand.get_observation())
    with pytest.raises(OSError):
        read_observation(robot)
    assert hand._device is device
    def recover():
        try:
            hand.get_observation()
        except OSError:
            return {}
    robot.get_observation = recover
    obs, trace = read_observation(robot)
    assert obs == {} and trace['composite_fallback']
    assert 'read failed' in trace['trace_error']


def test_legacy(tmp_path):
    path = tmp_path/'legacy.npz'
    calc = np.zeros((2,5,3))
    calc[0,2,2] = 120
    np.savez(path, time_s=[0,.08], phase=['lift']*2, calc_force=calc,
             raw_force=np.ones((2,5,120,3)))
    assert report(path, tmp_path/'report.csv') == {1}
