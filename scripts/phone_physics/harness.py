"""Versioned source snapshots, frozen validation and additive LeRobot indexing."""

import zipfile
from pathlib import Path

from .actions import analyze, partition, reviewed_contacts
from .assets import digest, geometry, initial
from .compliance import LAYOUT, collect
from .elastic import compliance
from .fit import calibrated, infer
from .records import (
    INBOX,
    RESULTS,
    ROOT,
    apply_review,
    assignments,
    load,
    read,
    resolve,
    scan,
    write,
)
from .replay import identify, shared_model, transfer
from .signals import summarize

REVIEW = ROOT / "configs/phone_physics/review.json"


def fingerprints():
    folder = Path(__file__).resolve().parent
    files = [
        folder / n
        for n in (
            "records.py",
            "actions.py",
            "signals.py",
            "assets.py",
            "compliance.py",
            "elastic.py",
            "native.py",
            "motion.py",
            "replay.py",
            "rig.py",
            "batch.py",
            "fit.py",
            "harness.py",
        )
    ]
    if REVIEW.exists():
        files.append(REVIEW)
    files += [
        ROOT / "risk_mvp/real/hand_kinematics.py",
        ROOT / "risk_mvp/real/arm_fk_audit.py",
        ROOT / "ur7e_xhand_sim/cameras.py",
        ROOT / "ur7e_xhand_sim/sources/cameras/cfg_reg_xhand.yaml",
        ROOT / "ur7e_xhand_sim/sources/cameras/rgb_intrinsics_20261208.json",
        ROOT / "risk_mvp/force_ctrl.py",
        ROOT / "risk_mvp/real/tactile.py",
        LAYOUT,
        LAYOUT.with_name("ur7e_xhand.urdf"),
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def reserve(name):
    RESULTS.mkdir(exist_ok=True, parents=True)
    for n in range(1, 10000):
        p = RESULTS / f"{name}_v{n}"
        try:
            p.mkdir()
        except FileExistsError:
            continue
        return p
    raise OSError("版本过多")


def run(name, mesh=None, validation=None, report=True, native=False):
    name = resolve(name)
    labels, catalog = scan()
    role = "validation" if validation else "fit"
    selected = assignments(labels, catalog, name, role)
    code = fingerprints()
    lock = None
    if validation:
        lock = read(Path(validation) / "freeze.json")
        if code != lock["code"]:
            raise ValueError("拟合代码已改变。请重新运行开发集并冻结后再验证。")
        if name in lock.get("names", [lock["name"]]):
            raise ValueError("跨物体验证需要不同物体")
    geom, mesh = geometry(name, mesh)
    prior, measured = initial(name, geom)
    if lock and prior.get("sha256") != lock["prior_hashes"].get(name):
        raise ValueError("冻结后对照先验已改变")
    path = INBOX / name / "physics_observations.json"
    calibration = read(path) if path.exists() else {}
    if set(calibration) - {"slip_onset_N", "uniaxial_strain", "notes"}:
        raise ValueError("未知的标定字段")
    if prior["model"] == "fem" and not prior["rounded"]:
        nu = calibrated(prior, calibration).get("nu", prior["nu"])
        try:
            geom["static_compliance"] = compliance(mesh, nu)
        except (ValueError, RuntimeError, ImportError, ArithmeticError) as exc:
            geom["compression_warning"] = str(exc)
    reviews = read(REVIEW) if REVIEW.exists() else {}
    summaries = []
    traces = []
    for row in selected:
        ep = load(*row)
        sha = digest(ep.path)
        rule = reviews.get(f"{ep.dataset}/{ep.episode}")
        original = len(ep.t)
        if rule:
            apply_review(ep, rule, sha)
        summary = summarize(ep)
        summary.update(sha256=sha, original_frames=original, review=rule)
        summary["metadata_sha256"] = digest(ep.path.parents[2] / "meta/info.json")
        if lock and summary["sha256"] in lock["episodes"]:
            raise ValueError("开发与验证使用了相同记录")
        if any(s["sha256"] == summary["sha256"] for s in summaries):
            raise ValueError("重复的 episode")
        analyze(ep, summary)
        if prior["model"] == "fem" and (
            prior.get("rounded") or "static_compliance" in geom
        ):
            radius = (geom["volume_m3"] * 3 / (4 * 3.141592653589793)) ** (1 / 3)
            collect(ep, summary, radius, geom.get("static_compliance"))
        print(
            f"{ep.dataset} #{ep.episode}  {len(ep.t)} 帧，{len(summary['events'])} 个抬升段，{len(summary['actions'])} 个接触窗口"
        )
        summaries.append(summary)
        traces.append(ep)
    protocol = partition(summaries)
    for ep, summary in zip(traces, summaries):
        entry = next(row for row in labels[ep.dataset] if row["episode"] == ep.episode)
        reviewed_contacts(ep, summary, entry.get("friction_windows", []))
    result = infer(summaries, prior, measured, geom, calibration, protocol)
    media = [] if report else None
    replay = identify(
        traces, summaries, measured, result["estimated"]["friction"], native, media
    )
    if lock and any(
        v in lock.get("videos", [])
        for s in summaries
        for v in s.get("replay_video_sha256", {}).values()
    ):
        raise ValueError("验证和开发使用了同一视频")
    replay.update(name=name, split=role, mass_kg=measured)
    if lock:
        transfer(replay, lock["shared_model"])
    result["diagnostics"]["pinch_replay"] = {
        k: v for k, v in replay.items() if k != "clips"
    }
    out = reserve(name)
    write(out / "replay.json", replay)
    if media:
        write(out / "frames.json", media)
    with zipfile.ZipFile(
        out / "source.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for rel in code:
            z.write(ROOT / rel, rel)
        for script in (
            "report.py",
            "review.html",
            "__main__.py",
            "__init__.py",
            "test_pipeline.py",
        ):
            p = Path(__file__).with_name(script)
            if p.is_file():
                z.write(p, p.relative_to(ROOT))
        z.write(ROOT / "identify_physics", "identify_physics")
        for item in [
            INBOX / name / "object.json",
            INBOX / name / "physics_prior.json",
            path,
            ROOT / "configs/phone_physics/priors" / f"{name}.json",
        ]:
            if item.is_file():
                z.write(item, item.relative_to(ROOT))
        for extra in (
            "dashboard.html",
            "overview.py",
            "replay.html",
            "replay_report.py",
            "test_replay.py",
        ):
            item = Path(__file__).with_name(extra)
            if item.is_file():
                z.write(item, item.relative_to(ROOT))
    if not validation:
        hashes = {
            p.stem: digest(p)
            for p in (ROOT / "configs/phone_physics/priors").glob("*.json")
        }
        hashes.update(
            {p.parent.name: digest(p) for p in INBOX.glob("*/physics_prior.json")}
        )
        write(
            out / "freeze.json",
            {
                "code": code,
                "prior_hashes": hashes,
                "method": "contact_bouts_v4",
                "shared_model": shared_model([replay]),
                "videos": [
                    v
                    for s in summaries
                    for v in s.get("replay_video_sha256", {}).values()
                ],
                "name": name,
                "episodes": [s["sha256"] for s in summaries],
            },
        )
    result.update(
        schema=4,
        name=name,
        split=role,
        geometry=geom,
        prior=prior,
        measured_mass_kg=measured,
        calibration=calibration,
        episodes=summaries,
        code=code,
        frozen_from=str(validation) if validation else None,
    )
    write(out / "physics.json", result)
    if result["genesis"] is not None:
        write(out / "genesis.json", result["genesis"])
    else:
        print("暂缓导出 Genesis", " ".join(result["pending"]))
    if report:
        from .report import render

        render(out, result, traces)
        if media:
            from .replay_report import single

            single(out, replay)
    print("结果", out)
    return out
