"""Passive, per-observation XHand diagnostics. No extra device reads or commands."""
from contextlib import contextmanager
import csv
from pathlib import Path
import time

import numpy as np

from .real_exec import forces_of

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
BOARD_FIELDS = ('id', 'sensor_id', 'commboard_err', 'jonitboard_err', 'tipboard_err')


@contextmanager
def override(obj, name, value):
    """Restore instance attributes exactly, including inherited methods."""
    own = name in vars(obj)
    old = vars(obj).get(name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if own:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


class ReadTrace:
    def __init__(self, device):
        self.device = device
        self.data = dict(read_count=0, read_ns=-1, error_code=-1, error_message='',
                         trace_error='', hand_fallback=False, composite_fallback=False,
                         board=np.full((12, len(BOARD_FIELDS)), -1, np.int64),
                         sdk=np.full((5, 121, 3), np.nan, np.float32))

    def __getattr__(self, name):
        return getattr(self.device, name)

    def read_state(self, *args, **kwargs):
        d = self.data
        d['read_count'] += 1
        try:
            result = self.device.read_state(*args, **kwargs)
        except Exception as exc:
            d['trace_error'] = repr(exc)
            raise
        d['read_ns'] = time.monotonic_ns()
        try:
            error, state = result
            d['error_code'] = int(error.error_code)
            d['error_message'] = str(error.error_message)
            for i, sensor in enumerate(state.sensor_data):
                for j, v in enumerate((sensor.calc_force, *sensor.raw_force)):
                    d['sdk'][i, j] = (v.fx, v.fy, v.fz)
            for i, joint in enumerate(state.finger_state):
                d['board'][i] = [int(getattr(joint, k)) for k in BOARD_FIELDS]
        except Exception as exc:
            # A diagnostic decoding error must not change the driver's result.
            d['trace_error'] = repr(exc)
        return result


def read_observation(robot):
    hand = robot.hand
    trace = ReadTrace(hand._device)
    fallback, get = hand._fallback_hand_state, hand.get_observation

    def mark_fallback():
        trace.data['hand_fallback'] = True
        return fallback()

    def observe_hand():
        try:
            return get()
        except Exception:
            trace.data['composite_fallback'] = True
            raise

    # Only intercept this synchronous observation on this hand instance.
    with override(hand, '_fallback_hand_state', mark_fallback), override(hand, 'get_observation', observe_hand):
        if hand._device is None:
            obs = robot.get_observation()
        else:
            with override(hand, '_device', trace):
                obs = robot.get_observation()
    try:
        norms = list(forces_of(obs, dict(zip(FINGERS, range(5)))).values())
    except (KeyError, ValueError, TypeError) as exc:
        norms = [np.nan]*5
        trace.data['trace_error'] += repr(exc)
    trace.data['observed_N'] = norms
    return obs, trace.data


def report(path, output, *, flagged_only=False):
    """Flag candidates for inspection only. Never use these rules for control."""
    with np.load(path, allow_pickle=False) as z:
        t, phases = z['time_s'], z['phase']
        obs = np.concatenate((z['calc_force'][:, :, None], z['raw_force']), axis=2)
        diag = 'sdk' in z
        sdk = z['sdk'] if diag else obs
        force = np.linalg.norm(sdk[:, :, 0], axis=-1)/10
        raw = sdk[:, :, 1:]
        load = np.linalg.norm(raw, axis=-1).sum(axis=-1)
        mismatch = (sdk != obs).any(axis=-1)
        if diag:
            fields = {k: z[k] for k in ('error_code', 'error_message', 'trace_error', 'read_ns', 'read_count',
                                        'hand_fallback', 'composite_fallback', 'board', 'observed_N')}
    flagged = set()
    with Path(output).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame', 'time_s', 'phase', 'finger', 'sdk_N', 'observed_N',
                         'array_norm_sum_counts', 'flags', 'error_code', 'error_message', 'trace_error'])
        for i, stamp in enumerate(t):
            common = []
            if diag:
                if fields['read_count'][i] != 1 or fields['trace_error'][i]:
                    common.append('trace_incomplete')
                if fields['read_ns'][i] >= 0 and fields['error_code'][i] != 0:
                    common.append('sdk_error')
                if (fields['board'][i, :, 2:] > 0).any():
                    common.append('board_error')
                for key in ('hand_fallback', 'composite_fallback'):
                    if fields[key][i]:
                        common.append(key)
            for j, finger in enumerate(FINGERS):
                flags = common.copy()
                if not np.isfinite(sdk[i, j]).all() or not np.isfinite(obs[i, j]).all():
                    flags.append('missing_data')
                elif diag:
                    if mismatch[i, j, 0]:
                        flags.append('calc_mismatch')
                    if mismatch[i, j, 1:].any():
                        flags.append('raw_mismatch')
                if (i and force[i-1, j] >= 1 and force[i, j] < .3*force[i-1, j]
                        and load[i-1, j] > 0 and load[i, j] >= .8*load[i-1, j]):
                    flags.append('force_drop_array_loaded')
                if flags:
                    flagged.add(i)
                elif flagged_only:
                    continue
                writer.writerow([i, round(stamp, 6), phases[i], finger,
                                 force[i, j] if diag else '', fields['observed_N'][i,j] if diag else force[i,j],
                                 load[i,j], '|'.join(flags),
                                 *([fields[k][i] for k in ('error_code', 'error_message', 'trace_error')]
                                   if diag else ['', '', ''])])
    print('触觉诊断', output, '可疑帧数', len(flagged), '前十帧', sorted(flagged)[:10],
          '' if diag else '旧记录仅能分析上层观测', flush=True)
    return flagged


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report(args.path, args.output)
