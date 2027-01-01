"""冻结的 hundred-L 单次复评，五指观察器不参与控制或选姿。"""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing
from unittest.mock import patch
import time

import numpy as np

from risk_mvp.baselines import lift_trace
from .protocol import L, ROOT, SEED, Recorder, verify_assets

OUT = ROOT / "ours"


@contextmanager
def monitor():
    original = L.monitor.F._evaluate_object

    def evaluate(oid, policy, lays, runner, seed, *args, **kw):
        sc = runner.sc
        run, step, reset = runner.run, sc.step, sc.reset
        result = {}
        rec = None
        phase = ""
        traces = {}
        lifts = {}
        lift = None

        def restart(*a, **k):
            nonlocal rec, phase, lift
            reset(*a, **k)
            rec, phase = Recorder(sc, lays), "approach"
            lift = lift_trace.LiftTrace(rec)

        def advance(target, ticks=1):
            if ticks != 1:
                raise ValueError("需要逐帧监测")
            step(target)
            if phase == "lift":
                lift.tick(len(rec.forces) + 1 == lift_end)
            else:
                rec.sample(phase == "hold")

        lift_end = None

        def capture(plans, on_phase_end=None):
            def end(fs, envs, ph):
                nonlocal phase, lift_end
                if ph == "close":
                    phase = "lift"
                    lift_end = len(rec.forces) + 120
                elif ph == "lift":
                    phase = "hold"
                elif ph == "hold":
                    records = rec.results(np.ones(len(lays), bool))
                    lifts.update(lift.rows(envs))
                    for e in envs:
                        if e in result:
                            raise ValueError("重复首抓")
                        result[e] = records[e]
                        traces[f"f{e}"] = np.asarray(rec.forces)[:, e]
                        traces[f"gap{e}"] = np.asarray(rec.gap)[:, e]
                        traces[f"support{e}"] = np.asarray(rec.support)[:, e]
                if on_phase_end:
                    on_phase_end(fs, envs, ph)

            return run(plans, on_phase_end=end)

        with patch.object(sc, "reset", restart), patch.object(sc, "step", advance), patch.object(
            runner, "run", capture
        ):
            rows = original(oid, policy, lays, runner, seed, *args, **kw)
        for row in rows:
            row["five"] = result[row["layout"]]
        lift_trace.save(OUT / oid, lifts)
        np.savez_compressed(OUT / oid / "five.npz", **traces)
        return rows

    with patch.object(L.monitor.F, "_evaluate_object", evaluate):
        yield


def replay(oid):
    dest = OUT / oid
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "score.json").exists():
        return oid
    frozen = L.K.read(L.plan_path(oid, SEED))
    L.J.save(dest / "plans.json", frozen)
    with (
        patch.object(L.J, "folder", return_value=dest),
        patch.object(L, "plan_path", return_value=dest / "plans.json"),
        patch.object(L.monitor, "record_hold", monitor),
    ):
        L.simulate(("eval", oid, SEED, L.FROZEN, []))
    rows = L.K.read(dest / "results.json")["records"]
    if len(rows) != 24 or L.K.read(dest / "verified.json") != frozen["key"]:
        raise ValueError(oid)
    L.J.save(
        dest / "score.json", dict(oid=oid, seed=SEED, key=frozen["key"], rows=[r["five"] for r in rows])
    )
    return oid


if __name__ == "__main__":
    verify_assets()
    start = time.monotonic()
    failed = []
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(replay, oid) for oid in L.data.split()["test"]]
        for job in jobs:
            try:
                print(job.result(), round(time.monotonic() - start, 1), flush=True)
            except Exception as exc:
                import traceback

                traceback.print_exc()
                failed.append(str(exc))
    if failed:
        raise RuntimeError(failed)
