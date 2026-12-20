"""Read XHand feedback without commanding joints or connecting the UR arm."""
import argparse
from collections import Counter
import time
from xhand_controller import xhand_control


def check(device, interface, frames):
    result = device.open_ethercat(interface)
    if result.error_code:
        raise RuntimeError(result.error_message)
    try:
        ids = device.list_hands_id()
        if len(ids) != 1:
            raise RuntimeError(f'Expected one hand, got {ids}')
        faults = Counter()
        peaks = [0.0]*5
        lows = [float("inf")]*5
        patterns = [set() for _ in range(5)]
        raw = [0]*5
        temps = [set() for _ in range(5)]
        for _ in range(frames):
            err, state = device.read_state(ids[0], True)
            if err.error_code:
                faults[('SDK', err.error_code, str(err.error_message))] += 1
                time.sleep(.05)
                continue
            if len(state.sensor_data) != 5 or len(state.finger_state) != 12:
                raise RuntimeError('Incomplete XHand state')
            faults.update({(field, int(j.sensor_id), int(getattr(j, field)))
                           for j in state.finger_state
                           for field in ('commboard_err', 'jonitboard_err', 'tipboard_err')
                           if getattr(j, field)})
            for i, sensor in enumerate(state.sensor_data):
                v = sensor.calc_force
                norm = (v.fx**2+v.fy**2+v.fz**2)**.5/10
                peaks[i] = max(peaks[i], norm)
                lows[i] = min(lows[i], norm)
                patterns[i].add((v.fx, v.fy, v.fz))
                raw[i] += any(x.fx or x.fy or x.fz for x in sensor.raw_force)
                temps[i].add(sensor.calc_temperature)
            time.sleep(.05)
        print('frames', frames, 'faults (frames per code)', dict(faults))
        for i, name in enumerate(('thumb','index','middle','ring','pinky')):
            print(name, 'min_N', round(lows[i],3), 'vectors', len(patterns[i]), 'peak_N', round(peaks[i],3), 'nonzero_array_frames', raw[i],
                  'calc_temperature_raw', sorted(temps[i]))
        print('An unloaded zero force does not establish sensor function.')
        return int(bool(faults))
    finally:
        device.close_device()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('interface')
    args = parser.parse_args()
    raise SystemExit(check(xhand_control.XHandControl(), args.interface, 200))
