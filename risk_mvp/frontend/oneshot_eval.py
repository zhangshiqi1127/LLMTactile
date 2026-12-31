"""One-shot 单物体首抓。复用 hundred-L 的观测、分段提起与判据，原样执行视觉模型的目标力。"""
from functools import partial
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_mvp import scene
from risk_mvp.frontend import dataset98 as data, harness as H, hundred_l as L, slip_reflex as FB
from risk_mvp.grasp import episode as GE


def _staged(orig):
    def run(sc, *args, on_tick, **kw):
        state = SimpleNamespace(phase=None)

        def tick(c, phase, all_touch):
            state.phase = phase
            on_tick(c, phase, all_touch)

        with FB.staged_lift(sc, state):
            return orig(sc, *args, on_tick=tick, **kw)

    return run


def _invalid(oid, lay):
    return dict(
        object=oid,
        layout=lay["layout"],
        yaw_deg=round(lay["yaw_deg"], 1),
        mu=round(lay["mu"], 3),
        mass_factor=round(lay["mass_factor"], 3),
        first="invalid_plan",
        final="invalid_plan",
        n_attempts=0,
        attempts=[],
        hold_check=None,
        mean_hold_N=None,
        **H.stages_of("invalid_plan"),
    )


def _save_signals(part, oid, traces, rows):
    # 无效摆放没有轨迹。沿用 L 的打包格式，保留真实环境编号。
    if set(traces) != {r["layout"] for r in rows}:
        raise ValueError(f"{oid} 有效抓姿与轨迹编号不符")
    for row in rows:
        trace = traces[row["layout"]]
        hold = trace["fn"][trace["phase"] == "hold"]
        if len(hold) != GE.PHASE_TICKS["hold"]:
            raise ValueError(f"{oid} 保持阶段记录不完整")
        row["mean_hold_N"] = float(hold.mean())
    with TemporaryDirectory(dir=part) as tmp:
        root = Path(tmp)
        (root / "traces").mkdir()
        with (root / "traces" / f"{oid}.pkl").open("wb") as f:
            pickle.dump(traces, f)
        L.J.save(root / "results.json", dict(records=rows))
        L.D.phone15.cmd_signals(SimpleNamespace(run=root))
        (root / "signals.npz").replace(part / "signals.npz")


def _evaluate(oid, seed, part, runner, expected_obs_hash, plans):
    lays = runner.lays
    if L.W.digest(H.first_observations(oid, lays, runner, seed)) != expected_obs_hash:
        raise ValueError(f"{oid} 实际观测与选姿输入不一致")
    live, rows = [], []
    for lay, plan in zip(lays, plans, strict=True):
        if plan is not None:
            p, err = H.api.validate(plan, enforce_force_limits=False)
            if err or set(plan["forces"]) != set(p["press"]) or max(p["forces"].values()) > FB.FMAX_N:
                raise ValueError(f"{oid} 摆放 {lay['layout']} 已冻结的计划或目标力无效")
            live.append(lay)
        rows.append(_invalid(oid, lay))
    if not live:
        return rows
    stream = iter(plans[lay["layout"]] for lay in live)
    policy = SimpleNamespace(plan=lambda obs: next(stream))
    # 只把有效原编号交给离台记录器。plan 模式直接跟踪指令，不使用真实质量或摩擦来改力。
    with (
        patch.object(H, "MAX_ATTEMPTS", 1),
        patch.object(H.api, "validate", partial(H.api.validate, enforce_force_limits=False)),
        patch.object(GE, "run_grasp_episode", _staged(GE.run_grasp_episode)),
        L.keep_observer(),
        L.monitor.record_hold(),
    ):
        measured = L.monitor.F._evaluate_object(oid, policy, live, runner, seed)
    _save_signals(part, oid, runner.traces, measured)
    for row in measured:
        rows[row["layout"]] = row
    return rows


def simulate(oid, seed, part, expected_obs_hash, plans):
    L.A.P.require_5090()
    split = data.split()
    group = "train" if oid in split["train"] else "test"
    if oid not in split[group] or seed != L.SEEDS[group] or len(plans) != L.N:
        raise ValueError(f"{oid} 分组、种子或摆放数量不符")
    part = Path(part)
    part.mkdir(parents=True, exist_ok=True)
    items = {oid: data.catalog()[oid]}
    assets = Path("ur7e_xhand_sim/generated").resolve()
    robot = (assets / "ur7e_xhand.urdf", L.K.read(assets / "tactile_layout.json"))
    L.A.C.install_sustained()
    with (
        patch.object(scene, "build", return_value=robot),
        patch.object(scene, "build_platform", return_value=(assets / "platform.urdf", None)),
        data.scene_assets(L.SOURCE, items),
    ):
        lays = data.layouts(H.layouts, items)(oid, L.N, seed)
        runner = H.SimRunner(oid, lays, backend="gpu", hold="plan", damage=True, trace=True)
        try:
            L.J.T.check_scene(runner.sc, items[oid]["mu"])
            if oid in data.SUPPORTS or oid == "ph_crisps":
                L.J.C.check_cookie(runner.sc)
            return _evaluate(oid, seed, part, runner, expected_obs_hash, plans)
        finally:
            runner.sc.scene.destroy()
