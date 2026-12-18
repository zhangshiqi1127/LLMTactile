"""Small CPU contact kernel shared by the profile search and Genesis."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "contact.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("contact_kernel.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        module = ct.CDLL(str(lib))
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    module.rollout.argtypes = [
        ct.c_int,
        ct.c_int,
        array,
        array,
        array,
        array,
        array,
        array,
    ]
    module.rollout.restype = ct.c_int
    module.batched.argtypes = [ct.c_int, ct.c_int, ct.c_double] + [array] * 10
    module.batched.restype = None
    return module


def checked_effort(effort, n):
    if effort is None:
        return np.full(n, -1.0)
    f = np.ascontiguousarray(effort, dtype=float)
    if f.shape != (n,) or not np.isfinite(f).all() or np.any((f < 0) & (f != -1)):
        raise ValueError("驱动力曲线异常")
    return f


def unpack(cfg):
    if cfg.shape[1] == 8:
        return cfg, np.zeros((len(cfg), 11))
    shape = np.ascontiguousarray(cfg[:, 8:])
    if (
        shape.shape[1] != 11
        or not np.isfinite(shape).all()
        or np.any(shape[:, :3] <= 0)
        or np.any(shape[:, 7] <= 0)
        or not np.allclose(np.linalg.norm(shape[:, 3:7], axis=1), 1, atol=1e-6)
        or np.any(shape[:, 9:] < 0)
        or np.any(shape[:, 10] >= 1)
    ):
        raise ValueError("定向接触配置无效")
    return np.ascontiguousarray(cfg[:, :8]), shape


def fast(t, cloud, settings, effort=None):
    t, cloud, cfg = [np.ascontiguousarray(x, float) for x in (t, cloud, settings)]
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or max(np.diff(t)) > 1
    ):
        raise ValueError("时间戳异常")
    if (
        cloud.ndim != 4
        or cloud.shape[:2] != (len(t), 2)
        or cloud.shape[2] == 0
        or cloud.shape[3] != 3
        or not np.isfinite(cloud).all()
    ):
        raise ValueError("指腹点阵异常")
    if (
        cfg.shape not in ((8,), (19,))
        or not np.isfinite(cfg).all()
        or min(cfg[:2]) <= 0
        or cfg[3] <= 0
        or min(cfg[2:5]) < 0
        or not 1e-6 <= cfg[5] <= 0.01
    ):
        raise ValueError("接触模型参数异常")
    out = np.empty((len(t), 5 if len(cfg) == 8 else 9))
    cfg, shape = unpack(cfg[None])
    force = checked_effort(effort, len(t))
    if force.min() < 0 <= force.max():
        raise ValueError("单条轨迹不能切换限力模式")
    if library().rollout(len(t), cloud.shape[2], t, cloud, cfg, force, out, shape):
        raise ArithmeticError("接触模型数值发散")
    return out


def wrench(dt, cfg, state, memory, a, b, effort=None, rotation=None, extra=None):
    count = len(cfg)
    if (
        cfg.shape not in ((count, 8), (count, 19))
        or state.shape != (count, 9)
        or memory.shape != (count, 3, 6)
        or not memory.flags.writeable
        or a.shape != b.shape
        or a.ndim != 4
        or a.shape[:2] != (count, 2)
        or a.shape[2] == 0
        or a.shape[-1] != 3
        or dt <= 0
    ):
        raise ValueError("接触力批次形状错误")
    cfg, shape = unpack(cfg)
    if rotation is None:
        if shape[:, 0].any():
            raise ValueError("有向接触需要当前四元数")
        rotation = np.zeros((count, 4))
    if extra is None:
        if shape[:, 9].any():
            raise ValueError("柔性反馈需要连续状态")
        extra = np.zeros((count, 3, 2))
    if (
        rotation.shape != (count, 4)
        or extra.shape != (count, 3, 2)
        or not extra.flags.writeable
    ):
        raise ValueError("姿态或滑移状态形状无效")
    out = np.empty((count, 8))
    library().batched(
        count,
        a.shape[2],
        dt,
        cfg,
        state,
        memory,
        a,
        b,
        checked_effort(effort, count),
        out,
        shape,
        rotation,
        extra,
    )
    return out
