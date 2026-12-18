"""Audit-only multimodal identification on a locked phone_physics batch."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import zipfile
import numpy as np
from .assets import digest
from .contact import groups, hashes, version
from .hand_response import records
from .harness import reserve, fingerprints
from .records import RESULTS, ROOT, read, write
from .grip_drive import geometry
from .joint_sensors import observations
from .joint_vision import observe
from .joint_fit import friction, elasticity, ACCEPT, MODES, grouped
from .joint_fem import templates


def snapshot():
    here = Path(__file__).resolve().parent
    files = [
        here / f
        for f in [
            "joint.py",
            "joint_vision.py",
            "joint_fit.py",
            "joint_fem.py",
            "joint_sensors.py",
            "__main__.py",
            "joint_report.py",
            "joint.html",
        ]
    ]
    return {**version(), **{str(f.relative_to(ROOT)): digest(f) for f in files}}


def summarize(events):
    counts = {}
    for k in [*MODES, "squeeze"]:
        cues = [e for e in events if e["kind"] == k]
        ok = [e for e in cues if e["status"] in ACCEPT]
        c = Counter(e["status"] for e in cues)
        counts[k] = dict(
            windows=len(cues),
            accepted=len(ok),
            groups=len(grouped(ok)),
            timing_tested=sum("stable" in e for e in ok),
            timing_stable=sum(bool(e.get("stable")) for e in ok),
            **c,
        )
    return counts


def gallery(s, ev, raw):
    """Raw pressure and XY at the three image instants, plus full force traces."""
    e = s.ep
    f = ev["frames"]
    ids = [f[0], f[len(f) // 2], f[-1]]
    fingers = ev["pair"] if "pair" in ev else [ev["finger"]]
    w = slice(f[0], f[-1] + 1)
    ev["trace"] = []
    for j in fingers:
        T = e.touch[w, j]
        ev["trace"].append(
            dict(
                finger=j,
                fn=T[:, 2].round(3).tolist(),
                ft=np.linalg.norm(T[:, :2], axis=1).round(3).tolist(),
                patches=[
                    [
                        [int(i), *raw[t, j, i].tolist()]
                        for i in np.flatnonzero(raw[t, j, :, 2] > 0)
                    ]
                    for t in ids
                ],
            )
        )
    ev["times_s"] = e.t[ids].round(3).tolist()


def analyze(job):
    folder, p, out, calib = job
    name = p["name"]
    body = p["estimated"]
    soft = body["model"] == "fem" and not p["geometry"]["thin_shell"]
    spans = []
    events = []
    for s in records(folder, p):
        xs, raw = observations(s, soft)
        spans.append(
            dict(
                dataset=s.ep.dataset,
                episode=s.ep.episode,
                frames=len(s.ep.t),
                rate=s.summary["rate_hz"],
                contacts=s.summary["contact_frames"],
                taxel_xy=int(np.any(raw[..., :2] != 0, axis=(1, 2, 3)).sum()),
                review=s.summary.get("review"),
                parquet=s.summary["sha256"],
                videos=s.summary.get("replay_video_sha256", {}),
            )
        )
        for i, x in enumerate(xs, len(events) + 1):
            x["id"] = f"{name}_{i:05d}"
        observe(s, xs, calib["camera_bias_px"], out / "evidence")
        for x in xs:
            if "images" in x:
                gallery(s, x, raw)
        events.extend(xs)
    if len(spans) != len(p["episodes"]) or not spans:
        raise ValueError(f"{name} 记录读取不全")
    for g in grouped(events):
        if len({e["part"] for e in g}) != 1:
            raise ValueError("同一接触跨拟合与留出")
        for e in g:
            if e["kind"] == "onset" and e["status"] in ACCEPT:
                e["followed_by_slide"] = any(
                    d["kind"] == "slide"
                    and d["status"] in ACCEPT
                    and d["finger"] == e["finger"]
                    and 0 <= d["frames"][0] - e["sample"] <= 6
                    for d in g
                )
    grid = templates(p, events)
    result = dict(
        name=name,
        split=p["split"],
        base=body,
        thin=p["geometry"]["thin_shell"],
        spans=spans,
        counts=summarize(events),
        friction=friction(events, body["friction"]),
        elasticity=elasticity(events, grid, body, calib),
        promotion=False,
    )
    file = out / "objects" / (name + ".json")
    write(file, dict(result, events=events))
    result["sha256"] = digest(file)
    print(
        name,
        "临界 / 持续 / 横向观测组",
        *(v["groups"] for v in result["counts"].values()),
        flush=True,
    )
    return result


def phase(jobs, out, calib, workers):
    args = [(f, p, out, calib) for f, p in jobs]
    if len(jobs) == 1 or workers == 1:
        return list(map(analyze, args))
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers)) as pool:
        return list(pool.map(analyze, args))


def run_joint(batch, contact, validate=False, workers=2):
    batch = batch.resolve()
    if batch.parent != RESULTS or workers < 1:
        raise ValueError("检查源批次路径与并行数")
    base = read(batch / "freeze.json")
    rows = read(batch / "runs.json")
    names = set(base["names"])
    if base["code"] != fingerprints():
        raise ValueError("源批次代码或标注已变化")
    if not names <= {r["name"] for r in rows} or len(rows) != len(
        {r["name"] for r in rows}
    ):
        raise ValueError("批次标签不完整或重复")
    dev = groups(batch, rows, names, "fit")
    refs = (
        [contact.resolve()]
        if contact
        else sorted(
            RESULTS.glob("contact_v[0-9]*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    )
    for ref in refs:
        if ref.parent != RESULTS or not (ref / "freeze.json").exists():
            continue
        lock = read(ref / "freeze.json")
        if (
            lock["batch"] == batch.name
            and lock["code"] == version()
            and lock["inputs"] == hashes(dev)
            and digest(ref / "calibration.json") == lock["calibration"]
        ):
            break
    else:
        raise ValueError("缺少与源批次匹配的已冻结 contact 标定，请先运行 contact")
    model = read(ref / "calibration.json")
    cal = {k: model[k] for k in ("pad", "pad_span", "camera_bias_px")}
    code = snapshot()
    out = reserve("joint")
    print(out, flush=True)
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for rel in code:
            z.write(ROOT / rel, rel)
    write(
        out / "protocol.json",
        dict(
            batch=batch.name,
            contact=ref.name,
            calibration=cal,
            calibration_sha=lock["calibration"],
            code=code,
            inputs=hashes(dev),
            protocol="within-object fit/check by whole bouts, algorithm transfer to validation objects",
            promotion=False,
        ),
    )
    results = phase(dev, out, cal, workers)
    if code != snapshot() or hashes(dev) != lock["inputs"]:
        raise ValueError("运行中源文件已变动")
    write(
        out / "freeze.json",
        dict(
            protocol=digest(out / "protocol.json"),
            objects={r["name"]: r["sha256"] for r in results},
        ),
    )
    if validate:
        val = groups(batch, rows, names, "validation")
        print("开发结果已冻结，单独验证", flush=True)
        results += phase(val, out, cal, workers)
        if code != snapshot():
            raise ValueError("运行中源文件已变动")
        write(
            out / "validation.json",
            dict(frozen=digest(out / "freeze.json"), inputs=hashes(val)),
        )
    xy = [
        np.round(
            (np.array(a["positions_link_m"]) @ a["sensor_to_link_rotation"])[:, :2]
            * 1000,
            2,
        ).tolist()
        for a in geometry()[1]
    ]
    write(
        out / "summary.json",
        dict(
            objects=results,
            counts=summarize_from_results(results),
            xy=xy,
        ),
    )
    from .joint_report import render

    render(out)
    return out


def summarize_from_results(results):
    counts = {}
    for kind in (*MODES, "squeeze"):
        c = Counter()
        for r in results:
            c.update(r["counts"][kind])
        counts[kind] = dict(c)
    return counts
