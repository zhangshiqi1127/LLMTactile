"""Frozen interaction search and held-out replay. No source parameters are overwritten."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import zipfile
import cv2
import numpy as np
from .assets import digest
from .contact import groups, version, hashes
from .behavior_step import curves, choose_step
from .harness import fingerprints, reserve
from .records import RESULTS, ROOT, read, write
from .behavior_data import ledger, eligible, samples, quality
from .behavior_model import measure, simulate
from .behavior_search import (
    KINDS,
    SHIFTS,
    SCALE,
    by_group,
    decision,
    profile,
    search,
    cost,
)


def snapshot():
    files = version()
    for name in (
        "behavior.py",
        "behavior_data.py",
        "behavior_search.py",
        "behavior_model.py",
        "behavior_kernel.cpp",
        "behavior_step.py",
        "behavior_media.py",
        "contact_render.py",
        "__main__.py",
    ):
        f = Path(__file__).with_name(name)
        files[str(f.relative_to(ROOT))] = digest(f)
    return files


def source_model(batch, ref):
    if batch.parent != RESULTS:
        raise ValueError("批次路径不合法")
    base = read(batch / "freeze.json")
    rows = read(batch / "runs.json")
    names = set(base["names"])
    if (
        base["code"] != fingerprints()
        or not names <= {r["name"] for r in rows}
        or len(rows) != len({x["name"] for x in rows})
    ):
        raise ValueError("批次代码、标注或名单不一致")
    dev = groups(batch, rows, names, "fit")
    options = (
        [ref.resolve()]
        if ref
        else sorted(
            RESULTS.glob("contact_v[0-9]*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    )
    for path in options:
        if path.parent != RESULTS or not (path / "freeze.json").is_file():
            continue
        lock = read(path / "freeze.json")
        if (
            lock["batch"] == batch.name
            and lock["code"] == version()
            and lock["inputs"] == hashes(dev)
            and lock["calibration"] == digest(path / "calibration.json")
            and lock["trials"] == digest(path / "search.json")
        ):
            break
    else:
        raise ValueError("需要同一批次且输入未改变的 contact 标定")
    model = read(path / "calibration.json")
    # The only learned inputs are the existing rigid-hand and development
    # command calibration. Never use historical object-specific parameters.
    by_name = {p["name"]: (f, p) for f, p in dev}
    if not set(model["sources"]) <= {
        n for n, (f, p) in by_name.items() if p["prior"]["model"] == "rigid"
    }:
        raise ValueError("手指标定来源异常")
    for record in read(path / "search.json")["train"]:
        f, p = by_name[record["name"]]
        part = ledger(p, read(f / "replay.json"))
        if not any(
            g["group"] == record["group"] and g["part"] == "fit" for g in part["groups"]
        ):
            raise ValueError("旧控制器用过本轮留出组，需重新标定")
    return rows, dev, path, model


def compact(c, obs):
    return dict(
        group=c.meta["group"],
        start=c.meta["start"],
        pair=c.meta["pair"],
        time=c.time.tolist(),
        pose=c.pose,
        z=[float(z) if np.isfinite(z) else None for z in obs.z],
        loaded=obs.force.round(3).tolist(),
        valid=obs.mask.tolist(),
        loading=obs.loading.tolist(),
        compression=(obs.gap[0] - obs.gap).round(3).tolist(),
        pressure=np.rint(obs.pressure * 255).astype("uint8").tolist(),
    )


def evaluate(folder, p, data, chosen, native):
    # Evaluate exactly the same candidate set on all held-out clips.
    trials = []
    meta = []
    keymap = {}
    for i, (c, cmd, obs) in enumerate(data):
        meta.append(compact(c, obs))
        for k, m in chosen.items():
            key = (i, m["mu"], m["E_Pa"])
            if key in keymap:
                continue
            keymap[key] = len(trials)
            trials.append(
                dict(
                    clip=i, config=cmd.settings(m), drive="governed", effort_N=cmd.limit
                )
            )
    clips = [c for c, _, _ in data]
    native_y = (
        curves(folder / "smoke.obj", p["measured_mass_kg"], clips, trials)
        if native
        else None
    )
    results = []
    for ix, trial in enumerate(trials):
        c, cmd, obs = data[trial["clip"]]
        cfg = trial["config"]
        fast = simulate(cmd.time, cmd.cloud, cfg, cmd.limit)
        y = native_y[ix] if native else fast
        if not np.isfinite(y).all():
            raise ArithmeticError("非有限输出")
        a = measure(cmd, obs, y, cfg, trace=True)
        a["fast"] = measure(cmd, obs, fast, cfg)
        a["integrator_delta_mm"] = (
            float(np.max(abs(y[:, 2] - fast[:, 2])) * 1000) if native else None
        )
        results.append(a)
    for i, info in enumerate(meta):
        info["results"] = {
            k: results[keymap[i, m["mu"], m["E_Pa"]]] for k, m in chosen.items()
        }
    scores = {
        k: by_group([(item["group"], item["results"][k]["metrics"]) for item in meta])
        for k in KINDS
    }
    stress = {}
    held = [(c.meta["group"], cmd, obs) for c, cmd, obs in data]
    try:
        for k in ["prior", "robust"]:
            stress[k] = [cost(profile(held, chosen[k], s)) for s in SHIFTS]
    except ArithmeticError:
        stress = {}
    return meta, scores, stress


def run_one(job):
    folder, p, model, out, native = job
    cv2.setNumThreads(1)
    replay = read(folder / "replay.json")
    name = p["name"]
    split = p["split"]
    part = ledger(p, replay)
    result = dict(
        name=name,
        split=split,
        directory=folder.name,
        partition=part,
        source=digest(folder / "physics.json"),
        asset=p["geometry"]["file"],
        material=p["prior"],
        mass_kg=p["measured_mass_kg"],
    )
    result["skip"] = eligible(p, part)
    if result["skip"]:
        return result
    print("拟合", name, flush=True)
    initial = dict(mu=p["prior"]["friction"], E_Pa=p["prior"]["E_Pa"])
    try:
        train = samples(folder, p, replay, model, "fit")
        bad = quality(p, train)
        step = choose_step(train, initial)
        print("共同步长", name, step, flush=True)
        fit = search(train, initial)
        fit["step_s"] = step
        # Diagnostic leave-one-bout-out, never uses the final evaluation split.
        fit["internal_checks"] = []
        if len(fit["groups"]) >= 2:
            for g in fit["groups"]:
                inner = [r for r in train if list(r[0].meta["group"]) != g]
                test = [
                    (g, cmd, obs) for c, cmd, obs in train if list(c.meta["group"]) == g
                ]
                try:
                    alt = search(inner, initial)["selected"]["robust"]
                    before = profile(test, initial, (0, 0))
                    after = profile(test, alt, (0, 0))
                    fold = dict(group=g, prior=before, robust=after, params=alt)
                except ArithmeticError:
                    fold = dict(group=g, unstable=True)
                fit["internal_checks"].append(fold)
        result.update(step_s=step, internal_checks=fit["internal_checks"])
        file = out / "fits" / (name + ".json")
        fit.update(
            name=name,
            source=result["source"],
            protocol=digest(out / "protocol.json"),
            fit_starts=[c.meta["start"] for c, _, _ in train],
            quality=bad,
        )
        write(file, fit)
        frozen = digest(file)
        result["fit_sha256"] = frozen
        print("候选已冻结，留出回放", name, fit["selected"]["robust"], flush=True)
        data = samples(folder, p, replay, model, "check")
        for _, cmd, _ in data:
            cmd.cfg[5] = step
        test_groups = {tuple(c.meta["group"]) for c, _, _ in data}
        if test_groups & set(map(tuple, fit["groups"])):
            raise RuntimeError("留出组泄漏")
        chosen = read(file)["selected"]
        clips, scores, stress = evaluate(folder, p, data, chosen, native)
        if digest(file) != frozen:
            raise RuntimeError("回放期间候选被改动")
        issues = sorted(set(bad + quality(p, data)))
        if native and any(
            x["integrator_delta_mm"] > 5
            for clip in clips
            for x in (clip["results"]["prior"], clip["results"]["robust"])
        ):
            issues.append("积分器轨迹偏差超过 5 mm")
        if any(
            f.get("unstable") or cost(f["robust"]) > cost(f["prior"])
            for f in fit["internal_checks"]
        ):
            issues.append("拟合组内部轮流留出未通过")
        n, m = len(fit["groups"]), len(test_groups)
        verdict = decision(
            scores, stress, issues, n, m, native, chosen["prior"] != chosen["robust"]
        )
        detail = out / "objects" / (name + ".json")
        write(detail, dict(name=name, fit_sha256=frozen, clips=clips))
        result.update(
            train=n,
            check=m,
            issues=issues,
            params=chosen,
            scores=scores,
            stress=stress,
            decision=verdict,
            joint_band=fit["joint_band"],
            sha256=digest(detail),
        )
        print(
            "完成",
            name,
            "留出综合误差",
            *[round(cost(scores[k]), 3) for k in ["prior", "robust"]],
            flush=True
        )
    except (ValueError, ArithmeticError) as exc:
        if isinstance(exc, ValueError) and not any(
            k in str(exc) for k in ("轮廓不可靠", "配准失败", "缺少未饱和")
        ):
            raise
        result["skip"] = "诊断失败，保留原参数。" + str(exc)
        print(name, result["skip"], flush=True)
    return result


def phase(jobs, model, out, native, workers):
    todo = [(f, p, model, out, native) for f, p in jobs]
    if workers == 1 or len(todo) == 1:
        return list(map(run_one, todo))
    with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as pool:
        return list(pool.map(run_one, todo))


def run_behavior(batch, ref=None, validate=False, workers=2, native=False, media=False):
    batch = batch.resolve()
    if workers < 1:
        raise ValueError("并行数必须为正数")
    rows, dev, source, model = source_model(batch, ref)
    out = reserve("behavior")
    print(out, flush=True)
    code = snapshot()
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for rel in code:
            z.write(ROOT / rel, rel)
    write(out / "calibration.json", model)
    protocol = dict(
        code=code,
        batch=batch.name,
        contact=source.name,
        calibration=digest(out / "calibration.json"),
        inputs=hashes(dev),
        engine="Genesis + external contact" if native else "CPU approximate",
        scales=SCALE,
        shifts_mm=SHIFTS,
        split="check veto for any original or replay group",
        primary="robust",
        conditions="measured arm trajectory, initial grasp state and preload, finger commands, retrospective clip boundaries",
        no_writeback=True,
    )
    write(out / "protocol.json", protocol)
    results = phase(dev, model, out, native, workers)
    if code != snapshot() or protocol["inputs"] != hashes(dev):
        raise ValueError("实验期间源码或数据已变动")
    write(out / "development.json", results)
    write(
        out / "freeze.json",
        dict(
            protocol=digest(out / "protocol.json"),
            development=digest(out / "development.json"),
        ),
    )
    if validate:
        val = groups(batch, rows, {p["name"] for f, p in dev}, "validation")
        train_hash = {s["sha256"] for f, p in dev for s in p["episodes"]}
        if any(s["sha256"] in train_hash for f, p in val for s in p["episodes"]):
            raise ValueError("验证记录重复")
        print("开发方法冻结，独立物体按相同协议适配", flush=True)
        write(
            out / "validation.json",
            dict(frozen=digest(out / "freeze.json"), inputs=hashes(val)),
        )
        results += phase(val, model, out, native, workers)
        if code != snapshot() or hashes(val) != read(out / "validation.json")["inputs"]:
            raise ValueError("验证期间源码或数据已变动")
    write(out / "summary.json", dict(engine=protocol["engine"], objects=results))
    if media:
        from .behavior_media import videos

        videos(out)
    from .behavior_report import report

    report(out)
    return out
