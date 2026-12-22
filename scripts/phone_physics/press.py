"""Offline stepped, vertical, fixed-table press identification."""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from risk_mvp.real.tactile import FINGERS

from .assets import digest, geometry, positive
from .compliance import LAYOUT, pad_radius
from .friction import indexed, load
from .friction_report import preview
from .friction_video import video
from .grip_drive import geometry as hand_geometry
from .harness import reserve
from .motion import transforms
from .press_fit import fit
from .records import INBOX, RECORD, ROOT, item_name, read, resolve, write

CONFIG = ROOT / "configs/phone_physics/press"


def policy(name):
    from risk_mvp.frontend.phone15 import PHONE27_SOFT_IDS, SPLIT_FILE, phone_objects

    sid = "ph_" + resolve(name).lower()
    split = read(SPLIT_FILE)
    stage = next(
        (k for k in ("train", "test") if any(s["id"] == sid for s in split[k])), "other"
    )
    if stage == "test" and os.getenv("FRONTEND_HOLDOUT") != "1":
        raise ValueError("测试物体需显式设置 FRONTEND_HOLDOUT=1")
    # Keep the published benchmark policy. New captures declare their own class.
    if (
        stage == "other"
        and sid not in phone_objects(include_unsplit=True)
        and sid not in PHONE27_SOFT_IDS
    ):
        meta = INBOX / resolve(name) / "object.json"
        if meta.is_file() and read(meta).get("body_type") == "soft":
            return {"split": stage, "body": "soft"}
    return {"split": stage, "body": "soft" if sid in PHONE27_SOFT_IDS else "rigid"}


def loading_windows(moves, start_ns, end_s):
    """Use completed motion boundaries, including key holds without a dwell."""
    windows = []
    phase = None
    for move in moves:
        label = move["event"]
        time = (move["monotonic_ns"] - start_ns) * 1e-9
        if label in ("e", "hold_e", "q", "hold_q"):
            down = label in ("e", "hold_e")
            if down and phase != "down":
                windows.append({"start": time, "end": None, "continuous": False})
            elif not down and phase == "down" and windows[-1]["end"] is not None:
                windows[-1]["end"] = time
            phase = "down" if down else "up"
            if label == "hold_e":
                windows[-1]["continuous"] = True
        elif phase == "down" and label in ("finished", "release"):
            windows[-1]["end"] = time
    if phase == "down" and moves[-1]["event"] in ("finished", "release"):
        windows[-1]["end"] = end_s
    return windows


def intervals(moves, start_ns, end_s, *, multi=False):
    """Only a confirmed stop can create an observation. Never infer travel from commands."""
    if not moves or moves[0]["event"] != "baseline":
        raise ValueError("缺少 baseline")
    times = np.array([(r["monotonic_ns"] - start_ns) * 1e-9 for r in moves])
    if np.any(np.diff(times) <= 0) or times[-1] > end_s + 0.2:
        raise ValueError("动作记录与采样时间不一致")
    result = []
    pending = None
    unloading = False
    for i, r in enumerate(moves[1:], 1):
        kind = r["event"]
        if kind in ("e", "q") and pending is None:
            if kind == "e" and unloading and not multi:
                raise ValueError("请将多个按压周期拆为独立 episode")
            unloading = kind == "q"
            pending = kind
        elif kind in ("hold_e", "hold_q") and pending is None:
            if kind == "hold_e" and unloading and not multi:
                raise ValueError("多周期记录请使用 object_press")
            unloading = kind == "hold_q"
            pending = kind
        elif kind == "release" and pending in ("hold_e", "hold_q"):
            # Key release ends a continuous move, not a settled observation.
            pending = None
        elif (
            kind == "release"
            and pending is None
            and moves[i - 1]["event"] == "finished"
        ):
            continue  # Short key tap ends after the completed step.
        elif kind == "halt" and pending and i == len(moves) - 1:
            # The last movement was interrupted. Do not infer a stop or a hold.
            pending = "halt"
        elif kind == "finished" and pending in ("e", "q"):
            stop = times[i + 1] if i + 1 < len(times) else end_s
            result.append(
                (
                    pending,
                    float(times[i]),
                    float(stop),
                    1000 * (moves[0]["pose"][2] - r["pose"][2]),
                )
            )
            pending = None
        else:
            raise ValueError("动作日志中的开始与结束事件未配对")
    if not result and not (multi and any(m["event"] == "hold_e" for m in moves)):
        raise ValueError("未找到完成的下压")
    return result, float(times[1]), pending


def kinematics(q, ids):
    parents, layout = hand_geometry()
    rot, wrist = transforms(q, "Flange_base_link", parents)
    if (
        np.max(np.linalg.norm(rot - rot[0], axis=(1, 2))) > 0.04
        or np.linalg.norm(np.ptp(wrist[:, :2], 0)) > 0.005
    ):
        raise ValueError("限固定朝向的竖直按压，检测到明显横移或旋转")
    tips, radii, cells = [], [], []
    for j in ids:
        T, c = transforms(q, layout[j]["link_name"], parents)
        p = np.asarray(layout[j]["positions_link_m"])
        z = (p @ T[:, 2, :, None]).min(axis=1).ravel() + c[:, 2]
        tips.append((z[0] - z) * 1000)
        radii.append(pad_radius(p))
        # Nominal local grid pitch only, not a calibrated contact area.
        distances = 1000 * np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
        cells.append(np.median(np.sort(distances, axis=1)[:, 1:5]) ** 2)
    return (
        (wrist[0, 2] - wrist[:, 2]) * 1000,
        np.column_stack(tips),
        np.array(radii),
        np.array(cells),
    )


@dataclass
class Trace:
    meta: dict
    moves: list
    steps: list
    clip: Path
    ft: np.ndarray
    wt: np.ndarray
    w: np.ndarray
    q: np.ndarray
    arm: np.ndarray
    tips: np.ndarray
    t: np.ndarray
    force: np.ndarray
    raw: np.ndarray
    radii: np.ndarray
    cells: np.ndarray
    first: float


def capture(root, config, row, info, size):
    number = row["episode"]
    i = number - 1
    fingers = row["fingers"]
    if not fingers or len(set(fingers)) != len(fingers):
        raise ValueError("请检查 fingers")
    ids = [FINGERS.index(k) for k in fingers]
    t, ft, force, raw, reused, clip, meta = load(
        root,
        info,
        number,
        size,
        config["camera"],
        object_press=config.get("mode") == "object_press",
    )
    stem = f"episode_{i:06d}"
    log = root / "tactile_hf" / (stem + ".moves.jsonl")
    moves = [json.loads(s) for s in log.read_text().splitlines() if s.strip()]
    with np.load(log.with_name(stem + ".npz"), allow_pickle=False) as z:
        start_ns = int(z["read_end_monotonic_ns"][0])
    path = root / info["data_path"].format(
        episode_index=i, episode_chunk=i // info["chunks_size"]
    )
    table = pq.read_table(
        path,
        columns=[
            "observation." + k
            for k in ["arm_read_end_monotonic_ns", "arm_tcp_force", "state"]
        ],
    )
    wt = (np.asarray(table[0].to_pylist()).ravel() - start_ns) * 1e-9
    w = np.asarray(table[1].to_pylist())
    names = info["features"]["observation.state"]["names"]
    cols = [
        names.index(f"{part}_joint_{j}.pos")
        for part, count in [("arm", 6), ("hand", 12)]
        for j in range(count)
    ]
    q = np.asarray(table[2].to_pylist())[:, cols]
    lag = np.max(abs(wt - ft))
    if lag > 0.035 or np.any(np.diff(wt) <= 0) or not np.isfinite(np.c_[q, w]).all():
        raise ValueError("腕力与手指时间或关节数据无效")
    multi = config.get("mode") in ("paired_press", "object_press")
    spans, first, pending = intervals(moves, start_ns, float(wt[-1]), multi=multi)
    windows = loading_windows(moves, start_ns, float(wt[-1]))
    starts = [w["start"] for w in windows]
    if not starts:
        raise ValueError("未找到下压指令")
    arm, tips, R, cells = kinematics(q, ids)
    free = wt < first - 0.05
    if free.sum() < 6 or np.ptp(arm[free]) > 0.5:
        raise ValueError("下压前静止空载段不足")
    zero = np.median(w[free], 0)
    steps = []
    skipped = 0
    for kind, a, b, travel in spans:
        ix = np.flatnonzero((wt >= max(a + 0.015, b - 0.25)) & (wt < b - 0.005))
        # Reject missed/unfinished steps, not fast reversals with real stationary samples.
        # A short stop can help locate the preload bracket. Keep its single
        # actual sample flagged, but never count it as a stable fit target.
        if len(ix) < (1 if multi else 2) or np.ptp(arm[ix]) > 0.28:
            skipped += 1
            continue
        mid = int(ix[len(ix) // 2])
        err = float(np.median(arm[ix]) - travel)
        if abs(err) > 0.65:
            raise ValueError("关节正解与已完成行程不一致，请检查时间戳和机器人型号")
        hf = (t >= max(a, wt[ix[0]] - 0.025)) & (t <= min(b, wt[ix[-1]] + 0.025))
        if not hf.any():
            raise ValueError("停留段缺失高频触觉")
        steps.append(
            {
                "phase": "load" if kind == "e" else "release",
                "cycle": int(np.searchsorted(starts, a, "right")),
                "clipped": bool(
                    (np.abs(force[hf][:, ids, :2]) >= 12.7).any()
                    or (force[hf][:, ids, 2] >= 25.5).any()
                    or (raw[hf][:, ids, :, 2] >= 255).any()
                    or (np.abs(raw[hf][:, ids, :, :2].astype(float)) >= 127).any()
                ),
                "time_s": float(wt[mid]),
                "stop_s": a,
                "next_s": b,
                "frame": mid,
                "samples": len(ix),
                "dwell_s": b - a,
                "arm_mm": float(np.median(arm[ix])),
                "log_error_mm": err,
                "finger_mm": np.median(tips[ix], 0).tolist(),
                "tip_mm": float(np.median(tips[ix].mean(1))),
                "wrist_N": np.median(w[ix], 0).tolist(),
                "taxels": np.median((raw[hf, :, :, 2] > 0).sum(2), 0).tolist(),
                "tactile_z_N": np.median(force[hf, :, 2], 0).tolist(),
            }
        )
    meta["sha256"][str(log.relative_to(root))] = digest(log)
    meta.update(
        cycle_starts_s=starts,
        loading_windows=windows,
        episode=number,
        fingers=fingers,
        max_lag_ms=float(lag * 1000),
        unconfirmed=pending,
        skipped_steps=skipped,
        wrist_zero_N=zero.tolist(),
        reused_frames=np.flatnonzero(reused).tolist(),
    )
    return Trace(
        meta,
        moves,
        steps,
        clip,
        ft,
        wt,
        w,
        q,
        arm,
        tips,
        t,
        force,
        raw,
        R,
        cells,
        first,
    )


def episode(root, config, row, info, size):
    name = resolve(row["name"])
    if row["surface"] not in ("flat", "round") or not 0 <= row["nu_assumed"] < 0.5:
        raise ValueError("请检查 surface 和 nu_assumed")
    obj = INBOX / name / "object.json"
    measured = read(obj)
    if measured.get("body_type") == "rigid":
        raise ValueError("刚体请勿做软体按压辨识")
    mass = measured.get("mass_g")
    mesh, _ = geometry(name)
    volume = mesh["volume_m3"]
    rho = positive(mass, "mass_g") / 1000 / volume if mass is not None else None
    tr = capture(root, config, row, info, size)
    steps, meta, R, cells = tr.steps, tr.meta, tr.radii, tr.cells
    wt, w, t, force = tr.wt, tr.w, tr.t, tr.force
    ids = [FINGERS.index(k) for k in row["fingers"]]
    zero = np.array(meta["wrist_zero_N"])
    object_r = (
        (3 * volume / (4 * np.pi)) ** (1 / 3) if row["surface"] == "round" else None
    )
    radius = 1 / (1 / R + 1 / object_r) if object_r else R
    stats = fit(steps, zero, radius, row["nu_assumed"], ids, cells)
    end = wt > wt[-1] - 0.5
    residue = np.median(force[t > t[-1] - 0.5, :, 2], 0)
    if np.max(residue) > 0.5:
        stats["issues"].append("末段触觉仍有载荷，未用触觉幅值拟合")
    if meta["unconfirmed"]:
        stats["issues"].append("末尾未完成指令已丢弃")
    result = dict(
        name=name,
        steps=steps,
        summary=stats,
        **meta,
        mass_g=mass,
        density_kg_m3=rho,
        mesh=mesh,
        object_sha256=digest(obj),
        nominal_cell_mm2=cells.tolist(),
        pad_radius_mm=(1000 * R).tolist(),
        effective_radius_mm=(1000 * radius).tolist(),
        end_wrist_z_N=float(np.median(w[end, 2]) - stats["zero_N"]),
        end_tactile_z_N=residue.tolist(),
    )
    return (
        result,
        tr.clip,
        tr.ft,
        np.c_[
            w[:, 2] - stats["zero_N"],
            tr.arm,
            tr.tips.mean(1),
            force[np.searchsorted(t, tr.ft), :, 2].sum(1),
        ],
    )


def new_config(ds, info, sizes, names=None, reference=False):
    """Build defaults from the current recording, independent of prior datasets."""
    if names is not None and len(names) != len(sizes):
        raise ValueError("--objects 需要按 episode 顺序逐条填写物体名，可重复")
    cameras = [
        key.split(".")[-1]
        for key in info["features"]
        if key.startswith("observation.images.")
    ]
    if not cameras:
        raise ValueError("缺少相机记录")
    camera = "cam_front" if "cam_front" in cameras else cameras[0]
    h, w = info["features"]["observation.images." + camera]["shape"][:2]

    def assumed_nu(i):
        if names:
            key = resolve(names[i])
            prior = ROOT / "configs/phone_physics/priors" / (key + ".json")
            if prior.is_file() and policy(key)["body"] == "soft":
                return read(prior).get("nu", 0.4)
        return 0.4

    def finger(k):
        if reference:
            return "index"
        log = RECORD / "press" / ds / "tactile_hf" / f"episode_{k - 1:06d}.moves.jsonl"
        if log.is_file():
            with log.open() as stream:
                first = next((json.loads(line) for line in stream if line.strip()), {})
            pose = first.get("press_pose")
            if pose in FINGERS:
                return pose
            if pose and names:
                raise ValueError(
                    f"第 {k} 条姿态 {pose} 无法确定单指，请用 --init 明确标注"
                )
        return "index"

    return {
        "dataset": ds,
        "mode": "rigid_reference" if reference else "object_press",
        "camera": camera,
        "size": [w, h],
        "roi": [0, 0, w, h],
        "episodes": [
            {
                "episode": k,
                "name": "table" if reference else (names[i] if names else ""),
                "fingers": [finger(k)],
                **({} if reference else {"nu_assumed": assumed_nu(i)}),
            }
            for i, k in enumerate(sorted(sizes))
        ],
    }


def main(argv):
    parser = argparse.ArgumentParser(
        prog="./identify_physics press", description=__doc__
    )
    parser.add_argument("dataset")
    parser.add_argument("--episode", type=int, help="条目编号，从 1 开始")
    parser.add_argument("--init", action="store_true", help="生成标注模板")
    parser.add_argument(
        "--reference", action="store_true", help="与 --init 联用，创建硬平面单指标注"
    )
    parser.add_argument(
        "--objects",
        nargs="+",
        metavar="NAME",
        help="按 episode 顺序给出物体名，临时单指配置，无需标注文件",
    )
    parser.add_argument(
        "--paired", action="store_true", help="显式使用标注中的硬平面参考，运行配对对照"
    )
    parser.add_argument(
        "--join",
        nargs="+",
        metavar="DATASET",
        help="合并同协议按压数据集，共享训练刚体参考",
    )
    parser.add_argument(
        "--hand-profile", type=Path, help="复用先前导出的 hand_profile.json"
    )
    a = parser.parse_args(argv)
    if (a.join or a.hand_profile) and (
        a.paired or a.init or a.reference or a.episode is not None
    ):
        parser.error("合并和共享参考仅支持完整的物体独立模式")
    if (a.paired and (a.objects or a.init)) or (a.reference and a.objects):
        parser.error("请分别使用 --paired、--objects 和 --reference")
    if a.reference and not a.init:
        parser.error("--reference 只用于创建模板，运行模式由标注决定")
    ds = item_name(a.dataset)
    root = RECORD / "press" / ds
    info, sizes = indexed(root, "press")
    path = CONFIG / (ds + ".json")
    if a.init:
        if path.exists():
            raise ValueError(f"已有标注 {path}")
        write(path, new_config(ds, info, sizes, a.objects, a.reference))
        print(path)
        return
    if a.objects:
        cfg = new_config(ds, info, sizes, a.objects)
    else:
        if not path.is_file():
            raise ValueError(
                f"请用 --objects 直接传入物体名，或先 ./identify_physics press {ds} --init 并填写标注"
            )
        cfg = read(path)
    if a.paired:
        if not cfg.get("reference") or not cfg.get("reference_episode"):
            raise ValueError("--paired 需要在配置里指定 reference 和 reference_episode")
        cfg["mode"] = "paired_press"
    if cfg.get("mode") not in (
        None,
        "single_press",
        "object_press",
        "paired_press",
        "rigid_reference",
    ):
        raise ValueError("未知按压模式")
    if (
        cfg["dataset"] != ds
        or sorted(r["episode"] for r in cfg["episodes"]) != sorted(sizes)
        or a.episode is not None
        and a.episode not in sizes
    ):
        raise ValueError("检查数据集、条数和编号")
    reference = cfg.get("mode") == "rigid_reference"
    paired = cfg.get("mode") == "paired_press"
    standalone = cfg.get("mode") == "object_press"
    if (a.join or a.hand_profile) and not standalone:
        parser.error("请使用 object_press 模式")
    if not reference:
        for r in cfg["episodes"]:
            if a.episode is None or a.episode == r["episode"]:
                rule = policy(r["name"])
                if rule["body"] == "rigid" and not standalone:
                    raise ValueError(
                        "该物体按刚体处理，请用 object_press 模式获取实测响应"
                    )
    if standalone:
        from .press_self import run
    elif paired:
        from .press_pair import evaluate, render
    elif reference:
        from .press_reference import evaluate, render
    else:
        from .press_report import render

    cv2.setNumThreads(1)
    folder = Path(__file__).parent
    files = [
        *([] if a.objects else [path]),
        LAYOUT,
        LAYOUT.with_name("ur7e_xhand.urdf"),
        root / "experiment.json",
        root / "meta/info.json",
        root / "meta/episodes.jsonl",
        *(
            [
                folder / f
                for f in (
                    "press_self.py" if standalone else "press_pair.py",
                    "press_self.html" if standalone else "press_pair.html",
                    "press_fem.py",
                    "elastic.py",
                    "press_reference.py",
                )
            ]
            if paired or standalone
            else (
                [folder / "press_reference.py", folder / "press_reference.html"]
                if reference
                else [folder / "press.html"]
            )
        ),
        *[
            folder / (s + ".py")
            for s in (
                "press",
                "press_fit",
                "press_report",
                "friction",
                "friction_video",
                "friction_report",
                "motion",
                "compliance",
                "assets",
                "grip_drive",
            )
        ],
    ]
    report = {
        "dataset": ds,
        "source": str(root.relative_to(ROOT)),
        "calibrated": False,
        "settings": cfg,
        "results": [],
        "hashes": {str(p.relative_to(ROOT)): digest(p) for p in files},
    }
    if standalone:
        from risk_mvp.frontend.phone15 import SPLIT_FILE

        for file in [
            SPLIT_FILE,
            ROOT / "risk_mvp/frontend/phone15.py",
            folder / "press_shared.py",
            folder / "press_shape.py",
            folder / "press_shell.py",
        ]:
            report["hashes"][str(file.relative_to(ROOT))] = digest(file)
        return run(root, info, sizes, cfg, report, a.episode, a.join, a.hand_profile)
    media = []
    for row in cfg["episodes"]:
        k = row["episode"]
        if a.episode is not None and k != a.episode:
            continue
        if paired:
            tr = capture(root, cfg, row, info, sizes[k])
            result, values = evaluate(tr, cfg, row, report["hashes"])
            clip, ft = tr.clip, tr.ft
            stats = result["summary"]
            print(
                f"[{k}/{len(sizes)}] {result['name']}  条件 E {stats['E_candidate_Pa'] / 1000:.1f} kPa  留出轮误差 {stats['test_mae_N']:.3f} N  未写入资产"
            )
            del tr
        elif reference:
            tr = capture(root, cfg, row, info, sizes[k])
            result, values = evaluate(tr, cfg, row, report["hashes"])
            clip, ft = tr.clip, tr.ft
            print(
                f"[{k}/{len(sizes)}] {row['name']} 单指参考点 {result['summary']['n']} 个，{'、'.join(result['summary']['issues'])}"
            )
            del tr
        else:
            result, clip, ft, values = episode(root, cfg, row, info, sizes[k])
            s = result["summary"]
            print(
                f"[{k}/{len(sizes)}] {result['name']}  指腹刚度 {s['k_tip_N_mm']:.3f} N/mm  Hertz 代理 {s['E_proxy_Pa'] / 1000:.1f} kPa  {'、'.join(s['issues'])}"
            )
        report["results"].append(result)
        roi = {"press": {"finger_box": cfg["roi"], "object_box": cfg["roi"]}}
        frames, _ = video(clip, roi, cfg["size"], sizes[k])
        movie = preview(result, frames, None, ft, {}, {})
        movie["values"] = values.round(4).tolist()
        media.append(movie)
    out = reserve("press_" + ds)
    write(out / "estimates.json", report)
    render(out, report, media)
    print((out / "index.html").as_uri())
    return out
