"""Collect XHand observations in memory. Render only after the robot disconnects."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

if __package__:
    from . import xhand_diagnostics as diagnostics
    from .rgb_record import RGBRecorder, FPS, video_times
    from .xhand_units import sdk_force_N
else:
    from rgb_record import RGBRecorder, FPS, video_times
    from xhand_units import sdk_force_N

ROOT = Path(__file__).resolve().parents[2]
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
AXES = ('fx', 'fy', 'fz')


def force_comparison(allocation, phases, vectors_N):
    """Compare planned and baseline-corrected measured vector magnitudes only."""
    phases = np.asarray(phases)
    close = np.flatnonzero(phases == 'close')
    if not close.size:
        return None
    solution = allocation['allocation']
    result = {}
    for finger, planned in zip(allocation['fingers'], solution['f'], strict=True):
        v = vectors_N[:, FINGERS.index(finger)].astype(float)
        norm = np.linalg.norm(v-v[close[0]], axis=1)
        means = {}
        for stage in ('lift', 'hold'):
            values = norm[phases == stage]
            means[stage] = float(values.mean()) if values.size and np.isfinite(values).all() else None
        result[finger] = dict(planned_normal_N=solution['finger_normal'][finger],
                              planned_norm_N=float(np.linalg.norm(planned)),
                              measured_mean_norm_N=means)
        if 'target_norm_N' in allocation.get('info', {}):
            result[finger]['target_norm_N'] = allocation['info']['target_norm_N'][finger]
    return result


class Recorder:
    def __init__(self, out=None):
        self.out = out
        self.compact = out is not None
        self.rgb = None
        self.rows = []
        self.phase = 'start'
        self.keys = [f'hand_tactile_sensor_{i}.{field}.{axis}' for i in range(5)
                     for field in ['calc_force']+[f'raw_force_{j}' for j in range(120)] for axis in AXES]

    def start(self, plan, poll):
        self.rgb = RGBRecorder(self.out)
        self.rgb.start(poll)

    def observe(self, robot):
        obs, trace = diagnostics.read_observation(robot)
        stamp = time.monotonic()
        data = np.fromiter((obs.get(k, np.nan) for k in self.keys), np.float32, len(self.keys))
        self.rows.append((stamp, self.phase, data.reshape(5, 121, 3), trace))
        return obs

    def save(self):
        if not self.rows:
            return
        out = self.out
        out.mkdir(parents=True, exist_ok=True)
        stamps, phases, values, traces = zip(*self.rows)
        metadata = {k: np.asarray([row[k] for row in traces]) for k in traces[0]}
        t = np.asarray(stamps)-stamps[0]
        values = np.stack(values)
        raw = values[:, :, 1:]
        mean = np.linalg.norm(raw, axis=-1).mean(axis=2)
        path = out/'tactile.npz'
        # Preserve the original SDK fields for existing offline consumers.
        np.savez_compressed(path, time_s=t, phase=phases, fingers=FINGERS, axes=AXES,
                            board_fields=diagnostics.BOARD_FIELDS, **metadata,
                            raw_force=raw, calc_force=values[:, :, 0], mean_magnitude=mean,
                            sdk_force_unit='0.1 N', raw_force_N=sdk_force_N(raw),
                            calc_force_N=sdk_force_N(values[:, :, 0]), mean_magnitude_N=sdk_force_N(mean))
        print('五指触觉数据', path, len(t), '帧', flush=True)
        if (out/'allocation.json').exists():
            try:
                report = force_comparison(json.loads((out/'allocation.json').read_text()),
                                          phases, sdk_force_N(values[:, :, 0]))
                if report:
                    (out/'force_comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False))
            except Exception as exc:
                print(f'合力对比导出失败: {exc}', file=sys.stderr, flush=True)
        try:
            flagged = diagnostics.report(path, out/'diagnostics.csv', flagged_only=self.compact)
            if self.compact and not flagged:
                (out/'diagnostics.csv').unlink()
        except Exception as exc:
            print(f'触觉诊断导出失败: {exc}', file=sys.stderr, flush=True)
        subprocess.run([ROOT/'.venv/bin/python', __file__, path], check=True)


@contextmanager
def recording(enabled, out):
    rec = Recorder(out) if enabled else None
    try:
        yield rec
    finally:
        if rec is not None:
            if rec.rgb is not None:
                rec.rgb.stop.set()
            try:
                rec.save()
            except Exception as exc:
                print(f'触觉数据或视频导出失败: {exc}', file=sys.stderr, flush=True)
            if rec.rgb is not None:
                try:
                    rec.rgb.finish([row[0] for row in rec.rows])
                except Exception as exc:
                    print(f'RGB 导出失败: {exc}', file=sys.stderr, flush=True)


def layout(model):
    path = ROOT/'ur7e_xhand_sim/sources/tactile'/f'{model}_sensor.json'
    rows = sorted(json.loads(path.read_text())['measurement_points'], key=lambda r: r['point'])
    xy = np.array([[r['x'], -r['y']] for r in rows])
    xy -= (xy.min(0)+xy.max(0))/2
    return np.rint(xy*min(172/np.ptp(xy[:, 0]), 206/np.ptp(xy[:, 1]))).astype(int)


def magnitudes_N(z):
    """Use explicit N fields when present, or decode the original SDK-only logs."""
    raw = z['raw_force_N'] if 'raw_force_N' in z else sdk_force_N(z['raw_force'])
    calc = z['calc_force_N'] if 'calc_force_N' in z else sdk_force_N(z['calc_force'])
    return np.linalg.norm(raw, axis=-1), np.linalg.norm(calc, axis=-1)


def render(path, out=None):
    import cv2
    import imageio_ffmpeg

    with np.load(path, allow_pickle=False) as z:
        t, phases = z['time_s'], z['phase']
        magnitude, resultant = magnitudes_N(z)
        means = magnitude.mean(axis=2)
    if not np.isfinite(magnitude).any():
        raise ValueError('No finite raw tactile data')
    # Shared colour scales across all fingers and all video frames.
    peak = max(float(np.nanmax(magnitude)), 1e-8)
    mean_peak = max(float(np.nanmax(means)), 1e-8)
    # OpenCV may interpret a 1-D array as either a row or a column.
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    palette = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO).reshape(256, 3)
    coords = [layout('t30')]+[layout('t16')]*4
    fps = FPS
    times = video_times(t[-1])
    indices = np.searchsorted(t, times, side='right')-1
    duration = max(t[-1], 1/fps)
    # Resample by elapsed time so manually paused intervals retain their duration.
    history = means[np.searchsorted(t, np.linspace(0, t[-1], 1040), side='right')-1].T
    history = palette[np.uint8(np.clip(np.nan_to_num(history/mean_peak), 0, 1)*255)]
    history = np.repeat(history, 27, axis=0)
    white, muted, accent = (247,246,238), (181,165,145), (188,230,108)

    def frame(i=None):
        avg = i is None
        grid = np.nanmean(magnitude, axis=0) if avg else magnitude[i]
        total = np.nanmean(resultant, axis=0) if avg else resultant[i]
        canvas = np.full((720,1280,3), (28,20,15), np.uint8)

        def label(txt, x, y, scale=.55, color=white, bold=1):
            cv2.putText(canvas, txt, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, bold, cv2.LINE_AA)

        label('XHAND   /   FIVE-FINGER TOUCH', 42, 48, .84, white, 2)
        label('RUN MEAN' if avg else phases[i].upper(), 775, 48, .7, accent, 2)
        label(f'{t[-1] if avg else t[i]:6.2f} s', 1090, 48, .7)
        label('Sensor XY   /   120 taxels per finger   /   taxel force magnitude (N)', 43, 84, .52, muted)
        canvas[71:84,900:1156] = palette
        label('0', 875, 85, .45)
        label(f'{peak:.3g} N', 1166, 85, .45)
        for f, name in enumerate(FINGERS):
            x = 40+242*f
            cv2.rectangle(canvas, (x,105), (x+230,452), (43,33,26), -1)
            label(name.upper(), x+17, 138, .62, white, 2)
            for (u,v), value in zip(coords[f], grid[f]):
                color = palette[int(255*min(float(value)/peak,1))].tolist() if np.isfinite(value) else (95,95,95)
                cv2.circle(canvas, (x+115+int(u),265+int(v)), 6, color, -1, cv2.LINE_AA)
            label(f'Mean   {grid[f].mean():.4g} N', x+15, 407, .56, accent)
            label(f'Force   {total[f]:.2f} N', x+15, 435, .5, muted)
        label('FINGER MEAN   /   time history', 42, 493, .6, white, 2)
        label(f'Scale   0 - {mean_peak:.4g} N', 926, 493, .48, muted)
        canvas[514:649,180:1220] = history
        for f, name in enumerate(FINGERS):
            label(name.capitalize(), 43, 534+27*f, .51)
        if not avg:
            cursor = 180+round(1039*t[i]/duration)
            canvas[514:649,cursor+1:1220] //= 4
            cv2.line(canvas, (cursor,508), (cursor,654), white, 2)
        for n in range(6):
            label(f'{t[-1]*n/5:.1f}s', 168+n*208, 680, .48, muted)
        return canvas

    out = path.parent if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out/'mean.png'), frame()):
        raise OSError('mean.png')
    tmp = out/'tactile.partial.mp4'
    writer = imageio_ffmpeg.write_frames(str(tmp), (1280,720), fps=fps, codec='libx264',
                                         pix_fmt_in='bgr24', pix_fmt_out='yuv420p', quality=7)
    writer.send(None)
    try:
        for i in indices:
            writer.send(frame(i).tobytes())
    finally:
        writer.close()
    if not tmp.stat().st_size:
        raise OSError('No video frames encoded')
    tmp.replace(out/'tactile.mp4')
    print('五指热力图视频和均值图', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--out', type=Path, help='Output directory, defaults to the input directory')
    args = parser.parse_args()
    render(args.path, args.out)
