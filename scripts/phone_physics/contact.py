"""Contact experiment. Separate fit, frozen transfer, conditional replay and reporting."""

import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from .assets import digest
from .contact_fit import OFFSETS, config, errors, identify, lifted, segments, z_mm
from .contact_pose import observe, register
from .drive_search import prior_config, search
from .grip_drive import aperture, attach, effort, reference_gain
from .hand_response import calibrate, evaluate, records
from .harness import fingerprints, reserve
from .kernel import fast
from .records import RESULTS, ROOT, item_name, read, write


def version():
    code = fingerprints()
    for name in [
        "contact.py",
        "contact_pose.py",
        "drive_search.py",
        "grip_drive.py",
        "contact_fit.py",
        "contact_native.py",
        "kernel.py",
        "contact_kernel.cpp",
        "hand_response.py",
    ]:
        path = Path(__file__).resolve().with_name(name)
        code[str(path.relative_to(ROOT))] = digest(path)
    return code


def groups(batch, rows, names, split):
    result = []
    for row in rows:
        if (row["name"] in names) != (split == "fit"):
            continue
        folder = batch.parent / item_name(row["directory"])
        if row["returncode"] or not row["native"]:
            raise ValueError("请先完成原生批量回放 --native")
        p = read(folder / "physics.json")
        if p["name"] != item_name(row["name"]) or p["split"] != split:
            raise ValueError(f"批次标签冲突 {folder}")
        result.append((folder, p))
    if not result:
        raise ValueError(f"没有 {split} 数据")
    return result


def prepare(jobs, model, out):
    eligible = []
    for folder, p in jobs:
        if p["estimated"]["model"] == "rigid":
            continue
        ok = p["prior"].get("rounded") and p["geometry"]["sphericity"] > 0.9
        replay = read(folder / "replay.json") if ok else None
        clips = []
        for s in records(folder, p):
            score = evaluate(s, model)
            if score:
                out.append(
                    dict(
                        name=p["name"],
                        split=p["split"],
                        dataset=s.ep.dataset,
                        episode=s.ep.episode,
                        **score,
                    )
                )
            if ok:
                part = list(segments(s, replay, model, p["geometry"]))
                observe(part, s)
                clips.extend(part)
        if not clips:
            continue
        keys = {}
        for c in clips:
            group = tuple(c.meta["group"])
            if keys.setdefault(group, c.meta["part"]) != c.meta["part"]:
                raise ValueError("抓取组跨越训练和检查分区")
        print(p["name"], "拟合与留出", len(clips), "段", flush=True)
        eligible.append((folder, p, clips, None))
    print("注册双视角姿态与真实网格桌面支撑", flush=True)
    register(eligible, model)
    return [
        (folder, p, clips, identify(clips, p["estimated"], model["pad"]))
        for folder, p, clips, _ in eligible
    ]


def pooled(items):
    profiles = [r[-1] for r in items if r[-1] is not None]
    if not profiles:
        raise ValueError("没有适合局部球面近似的开发物体与训练片段")
    obj = np.mean([np.array(p["objective"], float) for p in profiles], axis=0)
    if not np.isfinite(obj).any():
        raise ValueError("未找到共同的稳定候选")
    i, j = np.unravel_index(np.nanargmin(obj), obj.shape)
    return {
        "E_Pa": profiles[0]["grid_e"][i],
        "mu": profiles[0]["grid_mu"][j],
        "sources": [r[1]["name"] for r in items if r[-1]],
    }


def native_curves(mesh, mass, clips, trials):
    keys = {}
    data = {}
    which = []
    for r in trials:
        i, k = r["clip"], r["drive"]
        if (i, k) not in keys:
            n = len(keys)
            keys[i, k] = n
            c = clips[i]
            data.update(
                {f"t{n}": c.time, f"q{n}": c.angles[k], f"cloud{n}": c.paths[k]}
            )
        supplied = r.get("effort_N")
        data[f"budget{len(which)}"] = (
            np.full(len(clips[i].time), -1.0) if supplied is None else supplied
        )
        which.append(keys[i, k])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        np.savez(
            path / "job.npz",
            mesh=str(mesh),
            mass=mass,
            configs=[r["config"] for r in trials],
            which=which,
            n=len(keys),
            **data,
        )
        proc = subprocess.run(
            [sys.executable, "-u", "-m", "scripts.phone_physics.contact_native", tmp],
            cwd=ROOT,
            check=False,
        )
        if proc.returncode:
            raise ValueError(f"Genesis 回放失败 {mesh}")
        with np.load(path / "result.npz") as curves:
            return [curves[f"arr_{i}"] for i in range(len(trials))]


def measures(c, z):
    valid = np.isfinite(c.observed)
    return {
        "z_mm": z.round(4).tolist(),
        "mae_mm": float(np.mean(abs(z[valid] - c.observed[valid]))),
        "lifted": lifted(np.where(valid, z, np.nan)),
        "peak_mm": float(max(z[valid])),
        "all_frames_peak_mm": float(max(z)),
    }


def trace(c, track, coef):
    _, load, gap = errors(c, track, coef)
    extra = {}
    if track.shape[1] in (9, 13):
        extra = {
            "sliding_mm": track[:, -4:-2].round(4).tolist(),
            "retreat_mm": track[:, -2:].round(4).tolist(),
        }
    return dict(
        **extra,
        **measures(c, z_mm(track)),
        load_log_mae=float(load) if np.isfinite(load) else None,
        gap_mae_mm=float(gap) if np.isfinite(gap) else None,
        xy_mm=((track[:, :2] - track[0, :2]) * 1e3).round(3).tolist(),
        forces=track[:, 3:5].round(4).tolist(),
        peak_N=float(track[:, 3:5].max()),
    )


def legacy(batch, name, c, prior):
    file = batch / "arm" / f"{name}_measured_0.json"
    if not file.exists():
        return None
    source = read(file)
    if not source["stable"]:
        return None
    for v in source["clips"]:
        if v["group"] != c.meta["group"] or v["start"] != c.meta["start"]:
            continue
        for trial in v["trials"]:
            if trial["offset_mm"] == [0, 0] and np.isclose(
                trial["mu"], prior["friction"]
            ):
                z = np.array(trial["delta_mm"])[:, 2]
                if len(z) == len(c.time):
                    return measures(c, z)
    return None


def experiment(batch, job, model, shared, native, refit):
    folder, p, clips, prof = job
    body = p["estimated"]
    prior = p["prior"]
    pad = model["pad"]
    trials = []
    windows = []
    print(p["name"], "接触回放", flush=True)
    for i, c in enumerate(clips):
        v = c.meta
        settings = model["drive"]
        attach(c, prior_config(p, c, pad)[3], settings)
        limits = {
            k: effort(q[:, 6:], c.free, v["pair"], settings)
            for k, q in c.angles.items()
        }
        gaps = {k: aperture(q[:, 6:], v["pair"])[0] for k, q in c.angles.items()}
        w = {
            k: v[k]
            for k in [
                "group",
                "part",
                "start",
                "pair",
                "stop",
                "saturation_fraction",
                "weak_hold",
            ]
        }
        w.update(
            time=c.time.tolist(),
            observed=v["obs"][: len(c.time)],
            reliable=c.reliable.tolist(),
            loaded=c.load.round(4).tolist(),
            observed_lift=lifted(c.observed),
            initial_xyr_mm=(c.origin * 1000).tolist(),
            nominal_xyr_mm=(c.nominal * 1000).tolist(),
            old=legacy(batch, p["name"], c, prior),
            pose=c.pose,
        )
        windows.append(w)
        mu0, e0 = prior["friction"], prior["E_Pa"]

        def add(
            kind,
            m,
            e,
            drive="measured",
            shift=(0, 0),
            compliance=pad,
            *,
            limited=False,
            c=c,
            i=i,
            limits=limits,
            gaps=gaps,
        ):
            if drive not in c.paths:
                return
            response = c.response if limited else (0.0, 0.0)
            if kind in ("no_response", "no_response_pose"):
                response = (0.0, c.response[1])
            if kind == "dynamic":
                response = (c.response[0], 0.15 if not c.response[1] else 0.0)
            contact = replace(c, response=response)
            params = config(
                contact,
                body,
                m,
                e,
                compliance,
                nominal=kind == "nominal",
                shift=shift,
                patch=0 if kind == "point" else None,
            )
            bound = limits[drive] if limited else None
            traj = fast(c.time, c.paths[drive], params, bound)
            trials.append(
                {
                    "clip": i,
                    "kind": kind,
                    "drive": drive,
                    "shift": list(shift),
                    "mu": m,
                    "E_Pa": e,
                    "config": params,
                    "effort_N": bound.tolist() if limited else None,
                    "gap_error_mm": float(np.mean(abs(gaps[drive] - gaps["measured"]))),
                    "grip_joint_mae_rad": float(
                        np.mean(
                            abs(
                                c.angles[drive][:, 6:12] - c.angles["measured"][:, 6:12]
                            )
                        )
                    ),
                    "fast": trace(c, traj, params[3]),
                }
            )

        add("no_response", mu0, e0, "governed", limited=True)
        add("no_response_pose", mu0, e0, limited=True)
        add("dynamic", mu0, e0, "governed", limited=True)
        add("aligned", mu0, e0)
        add("point", mu0, e0)
        add("no_pad", mu0, e0, compliance=0)
        add("shared", shared["mu"], shared["E_Pa"])
        # Factorial comparisons share the identical original material prior.
        add("base_cmd", mu0, e0, "delay")
        add("base_anchor", mu0, e0, "anchored")
        add("limit_only", mu0, e0, "delay", limited=True)
        add("limited_anchor", mu0, e0, "anchored", limited=True)
        add("force_pose", mu0, e0, limited=True)
        add("control_only", mu0, e0, "governed")
        for shift in OFFSETS:
            add("governed", mu0, e0, "governed", shift, limited=True)
        if refit:
            add("refit_pose", refit["mu"], refit["E_Pa"], limited=True)
            add("refit_cmd", refit["mu"], refit["E_Pa"], "governed", limited=True)
        if not prof:
            continue
        mu, e = prof["mu"], prof["E_Pa"]
        add("E_only", mu0, e)
        add("mu_only", mu, e0)
        for shift in OFFSETS:
            add("joint", mu, e, shift=shift)
        for k in ["feedback", "delay", "anchored"]:
            add(k, mu, e, k)
        for label, value in zip(
            ("pad_low", "pad_high"), model["pad_span"], strict=True
        ):
            add(label, mu, e, compliance=value)
    if native:
        paths = native_curves(folder / "smoke.obj", body["mass_kg"], clips, trials)
        for r, t in zip(trials, paths, strict=True):
            r["native"] = trace(clips[r["clip"]], t, r["config"][3])
            r["native"]["rotation_wxyz"] = t[:, 5:9].round(8).tolist()
            r["solver_delta_mm"] = float(np.mean(abs(z_mm(t) - r["fast"]["z_mm"])))
    return {
        "name": p["name"],
        "directory": folder.name,
        "split": p["split"],
        "prior": prior,
        "nu": body["nu"],
        "mass_kg": body["mass_kg"],
        "profile": prof,
        "refit": refit,
        "clips": windows,
        "trials": trials,
        "promoted": False,
    }


def hashes(jobs):
    return {
        str(f.relative_to(ROOT)): digest(f)
        for folder, p in jobs
        for name in ["physics.json", "replay.json", "smoke.obj", "frames.json"]
        if (f := folder / name).exists()
    }


def run_contact(batch, native=False, validate=False):
    batch = batch.resolve()
    if batch.parent != RESULTS:
        raise ValueError(f"批次应位于 {RESULTS}")
    base = read(batch / "freeze.json")
    rows = read(batch / "runs.json")
    if base["code"] != fingerprints():
        raise ValueError("基础辨识代码或标注已变化，请重新运行 batch")
    names = set(base["names"])
    if not names <= {r["name"] for r in rows} or len(rows) != len(
        {r["name"] for r in rows}
    ):
        raise ValueError("批次重复或缺失")
    out = reserve("contact")
    print(out)
    dev = groups(batch, rows, names, "fit")
    model = calibrate([(f, p) for f, p in dev if p["estimated"]["model"] == "rigid"])
    scores = []
    items = prepare(dev, model, scores)
    shared = pooled(items)
    gain = reference_gain(
        [
            (p["name"], s)
            for f, p in dev
            if p["estimated"]["model"] == "rigid"
            for s in records(f, p)
        ],
        model,
    )
    print("开发集拟合指令响应与接触力", flush=True)
    candidates = search(items, model, gain)
    write(out / "search.json", candidates)
    model["drive"] = candidates["selected"]
    write(out / "calibration.json", model)

    def revised(jobs):
        for _, _, clips, _ in jobs:
            for c in clips:
                c.response = (
                    model["drive"]["recession_mm_N"],
                    model["drive"]["kinetic_drop"],
                )
        return {
            p["name"]: identify(
                clips, p["estimated"], model["pad"], drive=model["drive"]
            )
            for _, p, clips, _ in jobs
        }

    dev_profiles = revised(items)
    lock = {
        "code": version(),
        "batch": batch.name,
        "trials": digest(out / "search.json"),
        "refit_profiles": dev_profiles,
        "poses": [
            {"name": p["name"], "start": c.meta["start"], "pose": c.pose}
            for _, p, clips, _ in items
            for c in clips
        ],
        "acceptance": {
            "comparisons": [
                ["no_response", "governed"],
                ["no_response_pose", "force_pose"],
                ["governed", "dynamic"],
                ["base_cmd", "governed"],
                ["base_anchor", "governed"],
                ["aligned", "force_pose"],
                ["force_pose", "refit_pose"],
                ["governed", "refit_cmd"],
            ],
            "no_regression": ["miss", "height_mm", "load_log", "peak_log"],
            "promotion": False,
        },
        "inputs": hashes(dev),
        "calibration": digest(out / "calibration.json"),
        "shared": shared,
        "profiles": {p["name"]: r for f, p, c, r in items},
        "native": native,
    }
    write(out / "freeze.json", lock)
    import zipfile

    with zipfile.ZipFile(
        out / "fit_sources.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for path in lock["code"]:
            if path.startswith("scripts/phone_physics/"):
                z.write(ROOT / path, path)
    runs = []

    def process(jobs, refits):
        for job in jobs:
            result = experiment(
                batch, job, model, shared, native, refits[job[1]["name"]]
            )
            file = f"object_{len(runs) + 1}.json"
            write(out / file, result)
            runs.append(
                {"name": result["name"], "file": file, "sha256": digest(out / file)}
            )

    process(items, dev_profiles)
    if validate:
        if (
            version() != lock["code"]
            or digest(out / "calibration.json") != lock["calibration"]
        ):
            raise ValueError("开发方法发生变化")
        val = groups(batch, rows, names, "validation")
        devhash = {ep["sha256"] for _, p in dev for ep in p["episodes"]}
        if any(ep["sha256"] in devhash for _, p in val for ep in p["episodes"]):
            raise ValueError("开发与验证数据重复")
        write(
            out / "validation.json",
            {"frozen": digest(out / "freeze.json"), "inputs": hashes(val)},
        )
        tests = prepare(val, model, scores)
        process(tests, revised(tests))
    write(out / "runs.json", {"runs": runs, "joints": scores})
    from .contact_report import build

    build(out)
    return out
