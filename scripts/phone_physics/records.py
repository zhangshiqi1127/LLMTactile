"""LeRobot v2.1 inventory. Only indexed, complete Parquet episodes can be assigned."""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
INBOX = ROOT / "phone_captures"
RECORD = INBOX / "record"
RESULTS = ROOT / "outputs/phone_physics"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    ) as f:
        f.write(txt)
    os.replace(f.name, path)


def item_name(name):
    if (
        not isinstance(name, str)
        or not name.strip()
        or name != name.strip()
        or name.startswith(".")
        or "/" in name
        or "\\" in name
        or name == "record"
    ):
        raise ValueError(f"请填写有效的物体名 {name!r}")
    return name


def resolve(name):
    name = item_name(name)
    if (INBOX / name / "object.json").exists():
        return name
    hits = [
        p.parent.name
        for p in INBOX.glob("*/object.json")
        if p.parent.name != "record" and read(p).get("name") == name
    ]
    if len(hits) > 1:
        raise ValueError("name 重复，请使用物体文件夹名")
    return hits[0] if hits else name


def inventory(root):
    catalog = {}
    for meta in sorted(root.glob("*/meta/episodes.jsonl")):
        folder = meta.parent.parent
        info = read(meta.with_name("info.json"))
        data = {}
        for line in meta.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            i = rec["episode_index"]
            if type(i) != int or i < 0 or i + 1 in data:
                raise ValueError(f"{meta} 的 episode_index 重复或无效")
            path = folder / info["data_path"].format(
                episode_chunk=i // info["chunks_size"], episode_index=i
            )
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("记录路径超出数据集")
            if (
                not path.is_file()
                or pq.ParquetFile(path).metadata.num_rows != rec["length"]
                or rec["length"] < 2
            ):
                print("略过未完成的记录", folder.name, i + 1)
                continue
            data[i + 1] = path
        catalog[folder.name] = (data, info)
    return catalog


def scan(root=RECORD, update=True):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "episodes.json"
    catalog = inventory(root)
    manifest = read(path) if path.exists() else {"datasets": {}}
    labels = manifest["datasets"]
    for dataset, (paths, _) in catalog.items():
        rows = labels.setdefault(dataset, [])
        found = set()
        for row in rows:
            n = row["episode"]
            if (
                type(n) != int
                or n <= 0
                or n in found
                or row["split"] not in ("fit", "validation", "skip")
            ):
                raise ValueError(f"{dataset} 有重复或错误的编号或 split")
            found.add(n)
        for n in sorted(paths.keys() - found):
            rows.append({"episode": n, "name": "", "split": "fit"})
        rows.sort(key=lambda row: row["episode"])
    if update and (not path.exists() or manifest != read(path)):
        write(path, manifest)
    return labels, catalog


def assignments(labels, catalog, name, split):
    records = []
    for ds, rows in labels.items():
        for row in rows:
            if (
                not row.get("name")
                or row["split"] != split
                or resolve(row["name"]) != name
            ):
                continue
            n = row["episode"]
            if ds not in catalog or n not in catalog[ds][0]:
                raise ValueError(f"{ds} 第 {n} 条不可用，请检查标注和上传状态")
            records.append((ds, n, catalog[ds][0][n], catalog[ds][1]))
    if not records:
        raise ValueError(
            f"没有 {name} 的 {split} 记录，请检查 record/episodes.json 和 --validate"
        )
    return records


@dataclass
class Episode:
    dataset: str
    episode: int
    t: np.ndarray
    z: np.ndarray
    wrench: np.ndarray
    touch: np.ndarray
    rotation: np.ndarray
    velocity: np.ndarray
    saturated: np.ndarray
    path: Path
    xy: np.ndarray | None = None
    joints: np.ndarray | None = None
    pressure: np.ndarray | None = None
    arm: np.ndarray | None = None
    hand_lag_s: np.ndarray | None = None


def load(ds, n, path, info):
    col = "observation.state"
    fields = info["features"][col]["names"]
    index = {name: i for i, name in enumerate(fields)}
    if len(index) != len(fields):
        raise ValueError("重复 observation.state 列")
    required = [
        col,
        "episode_index",
        "frame_index",
        "observation.arm_tcp_force",
        "timestamp",
    ]
    clock = "observation.arm_read_end_monotonic_ns"
    if clock in info["features"]:
        required.append(clock)
    hand_clock = "observation.hand_read_end_monotonic_ns"
    if clock in required and hand_clock in info["features"]:
        required.append(hand_clock)
    table = pq.read_table(path, columns=required)

    def series(key):
        return np.asarray(table[key].to_pylist())

    if not (series("episode_index") == n - 1).all() or not np.array_equal(
        series("frame_index"), np.arange(len(table))
    ):
        raise ValueError("记录编号或帧顺序不一致")
    t = series(clock if clock in required else "timestamp").reshape(-1)
    t = (t - t[0]).astype(float) * (1e-9 if clock in required else 1.0)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("时间戳非递增")
    state = series(col)

    def select(keys):
        missing = set(keys) - index.keys()
        if missing:
            raise ValueError(f"缺少状态列 {sorted(missing)[:2]}")
        return state[:, [index[k] for k in keys]]

    pose = select([f"arm_ee_pose.{j:02}" for j in range(16)]).reshape(-1, 4, 4)
    if not np.allclose(pose[:, 3], [0, 0, 0, 1], atol=1e-4):
        raise ValueError("未知末端位姿布局")
    velocity = select([f"arm_joint_{j}.vel" for j in range(6)])
    touch = select(
        [f"hand_tactile_sensor_{j}.calc_force.f{a}" for j in range(5) for a in "xyz"]
    ).reshape(-1, 5, 3)
    saturated = ((touch[:, :, :2] <= -128) | (touch[:, :, :2] >= 127)).any(axis=2) | (
        touch[:, :, 2] >= 255
    )
    wrench = series("observation.arm_tcp_force")
    if wrench.shape != (len(t), 3) or not all(
        np.isfinite(x).all() for x in (touch, pose, wrench, velocity)
    ):
        raise ValueError("位姿或力传感器记录无效")
    arm_keys = [f"arm_joint_{i}.pos" for i in range(6)]
    arm = select(arm_keys) if set(arm_keys) <= index.keys() else None
    lag = (
        (
            series(hand_clock).reshape(-1).astype(np.int64)
            - series(clock).reshape(-1).astype(np.int64)
        )
        * 1e-9
        if hand_clock in required
        else None
    )
    keys = [f"hand_joint_{j}.pos" for j in range(12)]
    joints = select(keys) if set(keys) <= index.keys() else None
    keys = [
        f"hand_tactile_sensor_{j}.raw_force_{i}.fz"
        for j in range(5)
        for i in range(120)
    ]
    pressure = (
        select(keys).reshape(-1, 5, 120).clip(0) if set(keys) <= index.keys() else None
    )
    if any(
        x is not None and not np.isfinite(x).all() for x in (joints, pressure, arm, lag)
    ):
        raise ValueError("关节或触觉阵列无效")
    # Same scale as risk_mvp.real.tactile.decode_sdk_forces. Keep the sensor frame.
    return Episode(
        ds,
        n,
        t,
        pose[:, 2, 3],
        wrench,
        touch / 10.0,
        pose[:, :3, :3],
        velocity,
        saturated,
        path,
        pose[:, :2, 3],
        joints,
        pressure,
        arm,
        lag,
    )


def apply_review(ep, rule, sha):
    """Curated masks are scoped to immutable recordings and applied only in memory."""
    if rule["sha256"] != sha:
        raise ValueError(f"{ep.dataset}/{ep.episode} 已变更，请复核旧的排除标记")
    end = rule.get("end_exclusive", len(ep.t))
    if type(end) != int or not 6 <= end <= len(ep.t):
        raise ValueError("无效的排除区间")
    for key, value in vars(ep).items():
        if isinstance(value, np.ndarray):
            setattr(ep, key, value[:end])
    for j in rule.get("exclude_fingers", []):
        if type(j) != int or j not in range(5):
            raise ValueError("无效的排除手指编号")
        ep.touch[:, j] = 0
        ep.saturated[:, j] = False
        if ep.pressure is not None:
            ep.pressure[:, j] = 0
