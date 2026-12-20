"""Spool three RealSense streams off the control thread, then align to the touch timeline."""
import csv
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FPS = 15


def video_times(duration):
    return np.arange(int(np.ceil(duration*FPS))+1)/FPS


class RGBRecorder:
    def __init__(self, out):
        self.out = out
        config = ROOT/'ur7e_xhand_sim/sources/cameras/rgb_intrinsics_20261208.json'
        views = json.loads(config.read_text())['views']
        self.serials = {name: views[name]['serial'] for name in ('scene_front', 'scene_left', 'wrist')}
        self.stop = threading.Event()
        self.threads = []
        self.frames = {name: [] for name in self.serials}
        self.errors = {}

    def spool(self, name):
        return self.out/f'{name}.mjpg'

    def capture(self, name, serial):
        try:
            import cv2
            import pyrealsense2 as rs
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            pipe.start(cfg)
            try:
                with self.spool(name).open('wb') as stream:
                    while not self.stop.is_set():
                        frame = pipe.wait_for_frames(2000).get_color_frame()
                        stamp = time.monotonic()
                        if not frame:
                            continue
                        bgr = cv2.cvtColor(np.asanyarray(frame.get_data()), cv2.COLOR_RGB2BGR)
                        ok, data = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        if not ok:
                            raise OSError('JPEG encoding failed')
                        offset = stream.tell()
                        stream.write(data)
                        self.frames[name].append((stamp, offset, data.nbytes))
            finally:
                pipe.stop()
        except Exception as exc:
            self.errors[name] = str(exc)
            print(f'RGB {name} 录制失败: {exc}', file=sys.stderr, flush=True)

    def start(self, poll):
        for name, serial in self.serials.items():
            thread = threading.Thread(target=self.capture, args=(name, serial), daemon=True)
            thread.start()
            self.threads.append(thread)
        deadline = time.monotonic()+12
        while not all(len(frames) >= 5 for frames in self.frames.values()):
            poll(.05)
            if self.errors or time.monotonic() > deadline:
                missing = [name for name, frames in self.frames.items() if len(frames) < 5]
                raise RuntimeError(f'三路 RGB 未就绪 {missing}: {self.errors}')
        print('正前方、左侧、手腕 RGB 和五指触觉开始记录', self.out, flush=True)

    def finish(self, stamps):
        self.stop.set()
        for thread in self.threads:
            thread.join()
        if not stamps:
            for name in self.serials:
                self.spool(name).unlink(missing_ok=True)
            return
        times = video_times(stamps[-1]-stamps[0])
        meta = dict(serials=self.serials, fps=FPS, errors=self.errors, frames={})
        for name, frames in self.frames.items():
            try:
                source = np.array([f[0] for f in frames])-stamps[0]
                idx = np.searchsorted(source, times).clip(0, len(source)-1)
                prev = np.maximum(idx-1, 0)
                idx = np.where(abs(source[prev]-times) < abs(source[idx]-times), prev, idx)
                meta['frames'][name] = dict(captured=len(source), output=len(times),
                                          max_time_error_s=float(max(abs(source[idx]-times))))
                with (self.out/f'{name}.csv').open('w', newline='') as log:
                    writer = csv.writer(log)
                    writer.writerow(['video_time_s', 'capture_time_s', 'capture_index'])
                    writer.writerows(zip(times, source[idx], idx))
                self.encode(name, idx)
                self.spool(name).unlink()
            except Exception as exc:
                self.errors[name] = str(exc)
                print(f'RGB {name} 导出失败: {exc}', file=sys.stderr, flush=True)
        (self.out/'rgb.json').write_text(json.dumps(meta, indent=2))
        print('RGB 导出结束', self.out/'rgb.json', flush=True)

    def encode(self, name, indices):
        import cv2
        import imageio_ffmpeg
        tmp = self.out/f'{name}.partial.mp4'
        writer = imageio_ffmpeg.write_frames(str(tmp), (640, 480), fps=FPS, codec='libx264',
                                             pix_fmt_in='bgr24', pix_fmt_out='yuv420p', quality=7)
        writer.send(None)
        try:
            with self.spool(name).open('rb') as stream:
                for i in indices:
                    _, offset, size = self.frames[name][i]
                    stream.seek(offset)
                    pixels = cv2.imdecode(np.frombuffer(stream.read(size), np.uint8), cv2.IMREAD_COLOR)
                    writer.send(pixels.tobytes())
        finally:
            writer.close()
        if not tmp.stat().st_size:
            raise OSError('No RGB frames encoded')
        tmp.replace(self.out/f'{name}.mp4')
