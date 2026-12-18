"""Portable three-panel review reel for held-out grasps, without JavaScript."""

import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def export(out, clips, size):
    refined = any("governed" in c["modes"] for c in clips)
    left, right = ("base_cmd", "governed") if refined else ("joint", "delay")
    heading = (
        ["真机录像", "原指令模型", "首帧手势 + 新控制与限力"]
        if refined
        else ["真机录像", "仿真  ·  实测关节回放", "仿真  ·  只给手指指令"]
    )
    if any("no_response" in c["modes"] for c in clips):
        left, right = "no_response", "governed"
        heading = ["真机录像", "定向接触 · 关闭反馈", "定向接触 · 拟合设置"]
    selected = [
        c
        for c in clips
        if c["part"] == "check"
        and "front" in c["views"]
        and {left, right} <= c["modes"].keys()
    ]
    face = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
    if not selected or not face.exists():
        return False
    w, h = size
    title, reg = (ImageFont.truetype(str(face), px, index=2) for px in (30, 24))
    target = out / "compare.mp4"
    tmp = out / "compare.tmp.mp4"
    fps = 15
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{3 * w}x{h + 204}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-threads",
        "5",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        "-pix_fmt",
        "yuv420p",
        str(tmp),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as sink:
            for k, c in enumerate(selected):
                base = Image.new("RGB", (3 * w, h + 204), "#112634")
                pen = ImageDraw.Draw(base)
                name = {"apple": "苹果", "kiwifruit": "猕猴桃", "orange": "橘子"}.get(
                    c["name"], c["name"]
                )
                pen.text(
                    (20, 12),
                    f"{k + 1:02} / {len(selected):02}    {name}   ·   起始帧 {c['start']}",
                    font=title,
                    fill="white",
                )
                pen.text(
                    (3 * w - 18, 33),
                    "同一条真机记录   /   抬高量相对首帧",
                    font=reg,
                    anchor="rm",
                    fill="#bad4dd",
                )
                for j, label in enumerate(heading):
                    pen.rectangle(
                        [w * j, 68, w * j + w, 119],
                        fill=["#116559", "#2b5785", "#8c5129"][j],
                    )
                    pen.text((w * j + 18, 75), label, font=reg, fill="white")
                start = h + 120
                for j, key in enumerate(["real", left, right]):
                    if j:
                        t = c["modes"][key]
                        label = (
                            "抬起" if t["event"] is not None else "未持续抬起"
                        ) + f"   ·   平均高度误差 {t['mae']:.1f} mm"
                    else:
                        label = (
                            "抬起" if c["real_event"] is not None else "未持续抬起"
                        ) + "   ·   双视角估计"
                    pen.text((j * w + 18, start + 13), label, font=reg, fill="#e2edf1")
                src = cv2.VideoCapture(str(out / c["views"]["front"]["src"]))
                times = np.asarray(c["time"])
                # Preserve record order. Choose nearest source frame at each output time.
                used = -1
                try:
                    for second in np.arange(0, times[-1] + 0.5 / fps, 1 / fps):
                        i = int(np.argmin(abs(times - second)))
                        while used < i:
                            ok, img = src.read()
                            if not ok:
                                raise ValueError("对比视频帧缺失")
                            used += 1
                        frame = base.copy()
                        frame.paste(Image.fromarray(img[:h, :, ::-1]), (0, 120))
                        draw = ImageDraw.Draw(frame)
                        for j, z in enumerate(
                            [
                                c["observed"][i],
                                c["modes"][left]["z"][i],
                                c["modes"][right]["z"][i],
                            ]
                        ):
                            draw.text(
                                ((j + 1) * w - 18, 94),
                                "缺测" if z is None else f"{z:.1f} mm",
                                font=reg,
                                anchor="rm",
                                fill="white",
                            )
                        draw.rectangle(
                            (18, start + 60, 3 * w - 18, start + 65), fill="#344b5a"
                        )
                        draw.rectangle(
                            (
                                18,
                                start + 60,
                                18 + (3 * w - 36) * i / (len(times) - 1),
                                start + 65,
                            ),
                            fill="#7cded3",
                        )
                        sink.stdin.write(frame.tobytes())
                finally:
                    src.release()
            sink.stdin.close()
            if sink.wait():
                raise RuntimeError("三联视频导出失败")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return True
