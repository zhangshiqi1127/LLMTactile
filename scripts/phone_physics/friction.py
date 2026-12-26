"""Offline identification for dedicated XHand high-rate sliding captures."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from risk_mvp.real.tactile import FINGERS, decode_sdk_forces

from .assets import digest
from .compliance import LAYOUT
from .friction_fit import (
    analyze,
    direction_test,
    grouped_pairs,
    local_axes,
    matched_pairs,
    paired_check,
    series,
)
from .friction_reciprocal import interrupted_check, observe
from .friction_video import motion, video
from .friction_windows import estimate as window_estimate
from .friction_zero import audit
from .harness import reserve
from .records import RECORD, ROOT, item_name, read, write

CONFIG = ROOT / "configs/phone_physics/friction"


def indexed(root, mode="friction"):
    if read(root / "experiment.json")["mode"] != mode:
        raise ValueError(f"需要 mode={mode} 的数据")
    info = read(root / "meta/info.json")
    rows = [
        json.loads(x)
        for x in (root / "meta/episodes.jsonl").read_text().splitlines()
        if x.strip()
    ]
    sizes = {int(r["episode_index"]) + 1: int(r["length"]) for r in rows}
    if (
        len(sizes) != len(rows)
        or len(sizes) != info["total_episodes"]
        or not sizes
        or min(sizes.values()) < 3
        or sum(sizes.values()) != info["total_frames"]
    ):
        raise ValueError("episode 清单不完整")
    return info, sizes


def read_audit(z, ts, *, object_press=False):
    """A failed poll has no saved sample. Never synthesize force across gaps."""
    failed = int(z["failed_reads"])
    gap = float(np.max(np.diff(ts)) * 1e-6)
    result = {"failed_reads": failed, "max_gap_ms": gap}
    if not failed:
        return result
    # Only the slow press estimator works from synchronized (~15 Hz)
    # wrist/pose samples. Every such frame must still match a good SDK read.
    marks = z.get("failed_read_monotonic_ns")
    if (
        not object_press
        or marks is None
        or marks.shape != (failed,)
        or not np.all(np.diff(marks) > 0)
        or not (ts[0] < marks[0] <= marks[-1] < ts[-1])
        or np.isin(marks, ts).any()
        or failed / (len(ts) + failed) > 0.005
        or gap > 25
    ):
        raise ValueError("高频触觉存在缺读，未通过完整性检查")
    result["failed_read_s"] = ((marks - ts[0]) * 1e-9).tolist()
    return result


def load(root, info, number, size, camera, *, object_press=False):
    i = number - 1
    pattern = {
        "episode_index": i,
        "episode_chunk": i // info["chunks_size"],
        "video_key": "observation.images." + camera,
    }
    stem = f"episode_{i:06d}"
    source = root / "tactile_hf" / (stem + ".npz")
    link = root / "tactile_hf" / (stem + ".frames.npy")
    parquet = root / info["data_path"].format(**pattern)
    clip = root / info["video_path"].format(**pattern)
    with np.load(source, allow_pickle=False) as z:
        ts = z["read_end_monotonic_ns"]
        calc = z["tactile_calc_force"]
        raw = z["tactile_raw_force"]
        if (
            tuple(z["fingers"]) != FINGERS
            or size < 3
            or len(ts) < 10
            or calc.shape != (len(ts), 5, 3)
            or raw.shape != (len(ts), 5, 120, 3)
            or np.any(np.diff(ts) <= 0)
            or np.any(z["sdk_status"] != 0)
        ):
            raise ValueError(f"{stem} 高频触觉完整性检查失败")
        audit_info = read_audit(z, ts, object_press=object_press)
    frames = np.load(link, allow_pickle=False)
    fields = read(root / "experiment.json")["frame_columns"]
    if frames.shape != (size, len(fields)):
        raise ValueError(f"{stem} 图像时间戳长度错误")
    stamps = frames[:, fields.index("hand_read_end_monotonic_ns")]
    reused = frames[:, fields.index(camera.removeprefix("cam_") + "_reuse")].astype(
        bool
    )
    clock = "observation.hand_read_end_monotonic_ns"
    table = pq.read_table(
        parquet, columns=["episode_index", "frame_index", clock, "observation.state"]
    )
    ids = np.searchsorted(ts, stamps)
    if (
        np.any(np.diff(stamps) <= 0)
        or ids[-1] >= len(ts)
        or not np.array_equal(ts[ids], stamps)
        or not np.array_equal(stamps, np.asarray(table[clock].to_pylist()).ravel())
        or not np.array_equal(
            np.arange(size), np.asarray(table["frame_index"].to_pylist()).ravel()
        )
        or np.any(np.asarray(table["episode_index"].to_pylist()) != i)
    ):
        raise ValueError(f"{stem} 帧号或高频对齐失败")
    names = info["features"]["observation.state"]["names"]
    cols = [
        names.index(f"hand_tactile_sensor_{j}.calc_force.f{k}")
        for j in range(5)
        for k in "xyz"
    ]
    if not np.array_equal(
        np.asarray(table["observation.state"].to_pylist())[:, cols],
        calc[ids].reshape(size, -1),
    ):
        raise ValueError(f"{stem} parquet 与高频力不同源")
    t = (ts - ts[0]) * 1e-9
    ft = (stamps - ts[0]) * 1e-9
    force = decode_sdk_forces(calc, raw)["calc_force_sensor_N"]
    meta = {
        **audit_info,
        "samples": len(t),
        "frames": size,
        "hz": float((len(t) - 1) / t[-1]),
        "duration_s": float(t[-1]),
        "reused": int(reused.sum()),
        "frame_hz": float((size - 1) / (ft[-1] - ft[0])),
        "sha256": {
            str(p.relative_to(root)): digest(p) for p in (source, link, parquet, clip)
        },
    }
    return t, ft, force, raw, reused, clip, meta


def run_episode(root, config, row, info, size):
    number = row["episode"]
    views = {j: config["views"][j] for j in row["stages"]}
    if not views or not set(views).issubset(FINGERS):
        raise ValueError("需要逐指标注 stages")
    name = item_name(row["name"])
    t, ft, force, raw, reused, clip, meta = load(
        root, info, number, size, config["camera"]
    )
    images, origin = video(clip, views, config["size"], size)
    primary = {}
    flows = motion(images, origin, views, reused, primary)
    layout = read(LAYOUT)
    result = dict(episode=number, name=name, channels={}, **meta)
    traces = {}
    for finger, stage in row["stages"].items():
        j = FINGERS.index(finger)
        if stage is None:
            stage = [0, float(t[-1])]
        if len(stage) != 2 or not 0 <= stage[0] < stage[1] <= t[-1] + 0.1:
            raise ValueError(f"请检查第 {number} 条 {finger} 标注时间")
        baseline = audit(
            t, force[:, j], raw[:, j], row.get("unloaded_s", {}).get(finger, [])
        )
        axes = local_axes(layout, j, baseline["pressure"])
        data = series(t, force[:, j], raw[:, j], axes, stage, baseline=baseline)
        summary, events = analyze(data, ft, flows[finger])
        summary["sensitivity"] = []
        for min_n, min_px in ((0.6, 1.8), (1.0, 1.8), (0.8, 3.0)):
            alt = series(
                t,
                force[:, j],
                raw[:, j],
                axes,
                stage,
                min_normal=min_n,
                baseline=baseline,
            )
            check, _ = analyze(alt, ft, flows[finger], min_travel=min_px)
            summary["sensitivity"].append(
                {
                    "min_N": min_n,
                    "min_px": min_px,
                    "n": check["n_passes"],
                    "proxy": check["mu_k_proxy"],
                }
            )
        args = (
            events,
            data,
            baseline["pressure"],
            1000 * np.asarray(layout[j]["positions_link_m"]),
        )
        pairs = paired_check(*args)
        matched = matched_pairs(*args)
        strict = matched_pairs(*args, max_gap=2.0, max_ratio=1.25)
        grouped = grouped_pairs(*args)
        groups = grouped.pop("groups")
        summary.update(grouped)
        summary["recovered_passes"] = sum(
            not e["reason"]
            and e.get("tail_separated", False)
            and e.get("residual_overlap", 0) >= 0.70
            for e in events
        )
        summary["strict_count"] = len(strict)
        summary["direction_test"] = direction_test(events)
        summary["matched_count"] = len(matched)
        summary["matched_proxy"] = (
            float(np.median([m["angle_proxy"] for m in matched]))
            if len(matched) >= 2
            else None
        )
        result["channels"][finger] = {
            "reciprocal": observe(data, ft, flows[finger]),
            "window_fit": window_estimate(data, ft, flows[finger], args[-1]),
            "groups": groups,
            "matched": matched,
            "strict_matches": strict,
            "stage_s": stage,
            "summary": summary,
            "events": events,
            "pairs": pairs,
        }
        if views[finger].get("support_boxes"):
            masked = flows[finger].copy()
            masked[(ft < stage[0]) | (ft > stage[1])] = np.nan
            result["channels"][finger].update(
                primary_pairs=observe(data, ft, primary[finger]),
                interrupted_pairs=interrupted_check(data, ft, masked, args[-1]),
            )
        if config.get("index_sliding") and finger == "index":
            from .friction_patch import diagnostic, estimate

            if "primary_pairs" not in result["channels"][finger]:
                raise ValueError("食指往返辨识需要辅助运动区域")
            result["channels"][finger].update(
                saturated_fraction=float(data["saturated"].mean()),
                contact_patch=diagnostic(
                    data, ft, flows[finger], primary[finger], args[-1]
                ),
            )
            result["channels"][finger]["index_sliding"] = estimate(
                result["channels"][finger]
            )
        ids = np.searchsorted(t, ft)
        traces[finger] = np.column_stack(
            (
                force[ids, j, 2],
                np.linalg.norm(force[ids, j, :2], axis=1),
                flows[finger],
                data["n"][ids],
                data["ft"][ids],
                baseline["blocked"][ids],
            )
        )
        if fit := result["channels"][finger].get("index_sliding"):
            value = fit["mu"]
            display = f"{value:.3f}" if value is not None else "无"
            print(
                f"  食指滑动候选 μ {display}  {fit['groups']} 组  {fit['quality']}  {'、'.join(fit['notes'])}"
            )
            continue
        value = summary["mu_k_proxy"]
        display = f"{value:.3f}" if value is not None else "无"
        print(
            f"  {finger:>6}  {summary['n_passes']} 段  滑动力比 {display}  "
            f"同组往返 {summary['paired_groups']}/{summary['n_groups']} 组  "
            f"{summary['group_status']}  {'、'.join(summary['issues'])}"
        )
    return result, images, origin, ft, traces


def template(ds, sizes, names=None):
    if names is not None and len(names) != len(sizes):
        raise ValueError("--objects 请按 episode 顺序填写每条记录对应的物体名")
    ref = read(CONFIG / "1218_friction.json")
    return {
        "dataset": ds,
        "camera": ref["camera"],
        "size": ref["size"],
        "views": ref["views"],
        "episodes": [
            {
                "episode": k,
                "name": item_name(names[i]) if names else "",
                "stages": {"index": None},
            }
            for i, k in enumerate(sorted(sizes))
        ],
    }


def main(argv):
    parser = argparse.ArgumentParser(
        prog="./identify_physics friction", description=__doc__
    )
    parser.add_argument("dataset", help="phone_captures/record/friction 下的数据集名")
    parser.add_argument("--episode", type=int, help="只处理指定条目，从 1 开始")
    parser.add_argument("--init", action="store_true", help="生成标注模板")
    parser.add_argument(
        "--objects",
        nargs="+",
        metavar="NAME",
        help="沿用 1218 机位，整条测食指，按记录顺序给出物体名",
    )
    a = parser.parse_args(argv)
    ds = item_name(a.dataset)
    root = RECORD / "friction" / ds
    info, sizes = indexed(root)
    path = CONFIG / (ds + ".json")
    if a.init:
        if path.exists():
            raise ValueError(f"已有标注 {path}")
        write(path, template(ds, sizes, a.objects))
        print(path)
        return
    if path.is_file():
        config = read(path)
        if a.objects:
            raise ValueError("已有逐指标注，请去掉 --objects 以保留原有时段和空载记录")
    elif a.objects:
        config = template(ds, sizes, a.objects)
        path = CONFIG / "1218_friction.json"
        print("整条测食指，沿用 1218 相机和滑动方向，请在网页复核跟踪框")
    else:
        raise ValueError(
            f"请用 --objects 传入物体名，或先 ./identify_physics friction {ds} --init 并填写标注"
        )
    if config["dataset"] != ds or sorted(
        r["episode"] for r in config["episodes"]
    ) != sorted(sizes):
        raise ValueError("检查标注与原始数据集名称、条数和编号")
    if a.episode is not None and a.episode not in sizes:
        raise ValueError("找不到该条目")
    from .friction_report import preview, render

    cv2.setNumThreads(1)
    out = reserve("friction_" + ds)
    report = {
        "dataset": ds,
        "calibrated": False,
        "source": str(root.relative_to(ROOT)),
        "settings": config,
        "results": [],
        "hashes": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                path,
                LAYOUT,
                root / "experiment.json",
                root / "meta/info.json",
                root / "meta/episodes.jsonl",
                Path(__file__).resolve().parent / "joint_sensors.py",
                Path(__file__).with_name("friction.html"),
                ROOT / "risk_mvp/real/tactile.py",
                *sorted(Path(__file__).resolve().parent.glob("friction*.py")),
            ]
        },
    }
    media = []
    for row in config["episodes"]:
        k = row["episode"]
        if a.episode is not None and k != a.episode:
            continue
        print(f"[{k}/{len(sizes)}] {row['name']}")
        result, images, origin, ft, traces = run_episode(
            root, config, row, info, sizes[k]
        )
        report["results"].append(result)
        media.append(preview(result, images, origin, ft, traces, config["views"]))
    write(out / "estimates.json", report)
    if config.get("index_sliding"):
        from .friction_patch import evidence

        write(out / "sliding.json", evidence(report))
    render(out, report, media)
    print((out / "index.html").as_uri())
    return out
