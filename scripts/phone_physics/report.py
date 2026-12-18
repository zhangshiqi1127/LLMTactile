"""Local frame-by-frame contact review with aligned sensor traces."""

import base64
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .records import read


def thumbnails(ep, stride):
    info = read(ep.path.parents[2] / "meta/info.json")
    if not info.get("video_path") or not shutil.which("ffmpeg"):
        return {}
    path = ep.path.parents[2] / info["video_path"].format(
        episode_chunk=(ep.episode - 1) // info["chunks_size"],
        episode_index=ep.episode - 1,
        video_key="observation.images.cam_front",
    )
    if not path.is_file() or not path.resolve().is_relative_to(
        ep.path.parents[2].resolve()
    ):
        return {}
    with TemporaryDirectory() as d:
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-threads",
                    "2",
                    "-i",
                    str(path),
                    "-vf",
                    f"select='not(mod(n,{stride}))',scale=400:-2",
                    "-vsync",
                    "0",
                    "-frames:v",
                    str((len(ep.t) + stride - 1) // stride),
                    "-start_number",
                    "0",
                    "-q:v",
                    "5",
                    "-threads",
                    "2",
                    str(Path(d) / "%07d.jpg"),
                ],
                timeout=90,
                check=True,
                capture_output=True,
            )
        except (subprocess.SubprocessError, OSError):
            return {}
        return {
            int(p.stem) * stride: base64.b64encode(p.read_bytes()).decode()
            for p in sorted(Path(d).glob("*.jpg"))
        }


def render(out, result, traces):
    payload = {
        k: result[k]
        for k in (
            "name",
            "split",
            "estimated",
            "prior",
            "sources",
            "diagnostics",
            "warnings",
            "pending",
            "episodes",
        )
    }
    stride = max(1, int(np.ceil(sum(len(ep.t) for ep in traces) / 1800)))
    payload["traces"] = []
    for ep in traces:
        payload["traces"].append(
            {
                "t": ep.t.round(4).tolist(),
                "w": ep.wrench.round(3).tolist(),
                "z": (ep.z * 1000).round(2).tolist(),
                "touch": ep.touch.round(2).tolist(),
                "sat": ep.saturated.any(1).astype(int).tolist(),
                "images": thumbnails(ep, stride),
                "stride": stride,
            }
        )
    template = Path(__file__).with_name("review.html").read_text()
    if (out / "frames.json").exists():
        template = template.replace(
            '<div class="links">',
            '<div class="links"><a href="replay.html">双指回放</a>',
        )
    page = template.replace(
        "__PAYLOAD__",
        json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )
    (out / "index.html").write_text(page)
