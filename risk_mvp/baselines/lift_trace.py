"""首抓提起期的附加记录。force_index 从 0 起，指向同摆放 five.npz 的五指力帧。"""
import json
from pathlib import Path

import numpy as np

HZ = 60
LIFT = 120


class LiftTrace:
    """复用五指记录器同一次接触查询，原判分仍只接收提起末和保持的 121 帧。"""

    def __init__(self, recorder):
        self.rec = recorder
        self.sample = recorder.sample
        self.start = None
        self.gap = []
        self.support = []

    def tick(self, last):
        if self.start is None:
            self.start = len(self.rec.forces)
        if len(self.rec.forces) != self.start + len(self.gap) or last != (len(self.gap) + 1 == LIFT):
            raise ValueError("提起帧与五指记录不同步")
        self.sample(True)
        self.gap.append(self.rec.gap[-1])
        self.support.append(self.rec.support[-1])
        if not last:
            self.rec.gap.pop()
            self.rec.support.pop()

    def rows(self, envs, layouts=None):
        """按环境提取实际执行的帧。分手型回放时各组的提起起点可以不同。"""
        if not self.gap:
            return {}
        end = self.start + len(self.gap)
        forces = np.asarray(self.rec.forces[self.start : end])
        gap, support = np.asarray(self.gap), np.asarray(self.support, bool)
        if (
            forces.shape != (*gap.shape, 5)
            or gap.shape != support.shape
            or not np.isfinite(gap).all()
            or not np.isfinite(forces).all()
        ):
            raise ValueError("提起高度、支撑与五指力记录不完整")
        if len(self.gap) == LIFT and (
            not np.array_equal(gap[-1], self.rec.gap[0])
            or not np.array_equal(support[-1], self.rec.support[0])
        ):
            raise ValueError("提起末和保持起点不一致")
        result = {}
        for i in envs:
            layout = int(i if layouts is None else layouts[i])
            result[layout] = (self.start, gap[:, i], support[:, i], forces[:, i])
        return result


def save(folder, rows):
    """按摆放、帧号保存。gap 单位为米，forces 为牛顿，support 表示物体碰桌或支座。"""
    parts = []
    for layout, (start, gap, support, forces) in sorted(rows.items()):
        n = len(gap)
        parts.append((np.full(n, layout, dtype=int), np.arange(start, start + n), gap, support, forces))
    if parts:
        layout, index, gap, support, forces = (np.concatenate(c) for c in zip(*parts))
    else:
        layout, index = np.empty(0, int), np.empty(0, int)
        gap, support, forces = np.empty(0), np.empty(0, bool), np.empty((0, 5))
    path = Path(folder) / "lift.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, hz=HZ, layout=layout, force_index=index, gap=gap, support=support, forces=forces
    )
    tmp.replace(path)


def timeline(folder, layout, forces, gap, support):
    """完整回合返回连续 240 帧。旧记录只够复核保持期，返回 None。"""
    path = Path(folder) / "lift.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        use = data["layout"] == layout
        index = data["force_index"][use]
        height, contact = data["gap"][use], data["support"][use]
        forces = np.asarray(forces)
        if (
            int(data["hz"]) != HZ
            or len(gap) != 121
            or len(support) != 121
            or len(forces) < 240
            or not np.array_equal(index, np.arange(len(forces) - 240, len(forces) - 120))
            or not np.array_equal(data["forces"][use], forces[index])
            or height[-1] != gap[0]
            or contact[-1] != support[0]
        ):
            raise ValueError("无法对齐提起与保持记录")
        return dict(forces=forces[-240:], gap=np.r_[height, gap[1:]], support=np.r_[contact, support[1:]])


def protocol_path(folder, stamp, field, previous):
    """只允许从已核对的旧记录版本续跑。原协议留在原处，新采样代码单独登记。"""
    path = folder / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != stamp:
            files = dict(stamp[field])
            files.pop("lift_trace.py")
            files.update(previous)
            if old != {**stamp, field: files}:
                raise ValueError("已有记录与本次输入或代码版本不符")
            path = folder / "lift_protocol.json"
            if path.exists() and json.loads(path.read_text()) != stamp:
                raise ValueError("已有提起记录与本次输入或代码版本不符")
    return path
