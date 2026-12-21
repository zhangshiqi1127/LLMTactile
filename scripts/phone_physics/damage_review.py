"""Reproduce tactile summaries for manually reviewed video events. No threshold fitting."""

from pathlib import Path

import numpy as np

from .assets import digest
from .records import RECORD, inventory, load, read, write

DATASET = "1217_other"
# Frame numbers are zero based. The physical ranges are design choices for simulation.
EVENTS = {
    "phone_crisps": {
        "name": "Crisps",
        "episode": 9,
        "start": 225,
        "event": 372,
        "confirm": 374,
        "camera": "right",
        "observation": "正面第 371 帧外形仍完整，372 帧分离，右侧第 374 帧可见两片。早先承受过更大的持续力。",
        "outcome": "visible_fracture",
        "previous_sim_N": [0.2, 2.0],
        "range_N": [0.2, 1.0],
    },
    "phone_cupcake_liner": {
        "name": "Cupcake_Box",
        "episode": 5,
        "start": 254,
        "event": 291,
        "confirm": 343,
        "camera": "front",
        "observation": "第 291–292 帧杯口明显折弯，松手后第 343 帧已回弹。不能确认永久折痕或撕裂。",
        "outcome": "buckling_recovered",
        "previous_sim_N": [0.5, 2.5],
        "range_N": [0.4, 1.5],
    },
}


def window(ep, first, last):
    """Peak by finger and largest three-frame minimum, never pooled across fingers."""
    force = ep.touch[first : last + 1, :, 2]
    if len(force) < 3 or last >= len(ep.t) or first < 0:
        raise ValueError("损伤复核时间窗不完整")
    held = np.lib.stride_tricks.sliding_window_view(force, 3, axis=0).min(axis=-1)
    peak, j = np.unravel_index(force.argmax(), force.shape)
    return {
        "frames": [first, last],
        "peak_N": float(force.max()),
        "peak_frame": first + int(peak),
        "peak_finger": ["thumb", "index", "middle", "ring", "little"][j],
        "three_frame_N": float(held.max()),
        "saturated": bool(ep.saturated[first : last + 1].any()),
    }


def audit():
    paths, info = inventory(RECORD)[DATASET]
    names = {
        v["episode"]: v["name"]
        for v in read(RECORD / "episodes.json")["datasets"][DATASET]
    }
    result = {}
    for key, label in EVENTS.items():
        k = label["episode"]
        if names[k] != label["name"]:
            raise ValueError("物体与复核标注不一致")
        ep = load(DATASET, k, paths[k], info)
        event = label["event"]
        if len(ep.t) <= label["confirm"]:
            raise ValueError("缺少确认帧")
        files = [paths[k]] + [
            RECORD
            / DATASET
            / info["video_path"].format(
                episode_chunk=(k - 1) // info["chunks_size"],
                episode_index=k - 1,
                video_key="observation.images.cam_" + c,
            )
            for c in sorted({"front", label["camera"]})
        ]
        result[key] = dict(
            **label,
            dataset=DATASET,
            fps=info["fps"],
            event_s=round(float(ep.t[event]), 3),
            earlier=window(ep, label["start"], event - 11),
            preceding=window(ep, event - 10, event - 1),
            transition=window(ep, event - 2, event + 2),
            sha256={
                f.relative_to(RECORD / DATASET).as_posix(): digest(f) for f in files
            },
        )
    return {
        "note": "按人工复核的首个可见变化帧统计单指法向力，帧号从零开始。过渡窗含事后样本，15 Hz 三帧与仿真三步时长不同。范围为保守的仿真设定，未标定真实损伤力。",
        "objects": result,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    write(parser.parse_args().out, audit())
