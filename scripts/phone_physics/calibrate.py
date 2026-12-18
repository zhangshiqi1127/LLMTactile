"""Read frozen phone records or controlled test files, without modifying assets."""

import zipfile
from pathlib import Path

from .assets import digest
from .harness import reserve
from .material_evidence import analyze
from .material_trials import TOL, analyze_trials
from .records import INBOX, RESULTS, ROOT, item_name, read, write


def checked(path, expected):
    if not expected or digest(path) != expected:
        raise ValueError(f"冻结记录不匹配 {path}")
    return read(path)


def inputs(source, behavior):
    protocol = read(source / "protocol.json")
    lock = read(source / "freeze.json")
    if lock["protocol"] != digest(source / "protocol.json"):
        raise ValueError("联合辨识协议摘要不一致")
    val = {}
    if (source / "validation.json").exists():
        val = read(source / "validation.json")
        if val["frozen"] != digest(source / "freeze.json"):
            raise ValueError("验证目录与开发组不一致")
    batch = RESULTS / item_name(protocol["batch"])
    contact = RESULTS / item_name(protocol["contact"])
    if digest(contact / "calibration.json") != protocol["calibration_sha"]:
        raise ValueError("手指标定与联合辨识不同源")
    # The direction test uses the current kinematics. Do not mix different
    # sensor layouts or extraction conventions with stored event vectors.
    for name, sha in protocol["code"].items():
        if (
            Path(name).name
            in {
                "tactile_layout.json",
                "ur7e_xhand.urdf",
                "hand_response.py",
                "joint_sensors.py",
                "grip_drive.py",
                "records.py",
                "actions.py",
            }
            and digest(ROOT / name) != sha
        ):
            raise ValueError(f"{name} 已变更，请从同源批次重新提取事件")
    folders = {
        s["name"]: RESULTS / item_name(s["directory"])
        for s in read(batch / "runs.json")
    }
    replay = {}
    if behavior:
        b = read(behavior / "protocol.json")
        if (b["batch"], b["contact"], b["calibration"]) != (
            batch.name,
            contact.name,
            protocol["calibration_sha"],
        ):
            raise ValueError("需选择同源的回放结果")
        replay = {o["name"]: o for o in read(behavior / "summary.json")["objects"]}
    rows = read(source / "summary.json")["objects"]
    names = [item_name(s["name"]) for s in rows]
    if len(set(names)) != len(names) or set(lock["objects"]) != {
        s["name"] for s in rows if s["split"] == "fit"
    }:
        raise ValueError("联合辨识名单冲突")
    for s in sorted(rows, key=lambda r: r["split"]):
        name = s["name"]
        if s["split"] not in ("fit", "validation"):
            raise ValueError("未知数据分组")
        dev = s["split"] == "fit"
        expected = lock["objects"][name] if dev else s["sha256"]
        joint = checked(source / "objects" / (name + ".json"), expected)
        folder = folders[name]
        p = folder / "physics.json"
        hashes = protocol["inputs"] if dev else val["inputs"]
        body = checked(p, hashes[str(p.relative_to(ROOT))])
        r = analyze(folder, body, joint, protocol["calibration"])
        r["input_sha256"] = {"physics": digest(p), "joint": expected}
        if behavior:
            record = replay[name]
            if record["directory"] != folder.name or record["split"] != s["split"]:
                raise ValueError("回放使用不同版本")
            r["behavior"] = {
                k: record[k]
                for k in ("train", "check", "skip", "decision")
                if k in record
            }
        path = INBOX / name / "calibration/trials.json"
        if path.exists():
            r["controlled"] = analyze_trials(
                path, name, body["estimated"]["model"] == "rigid"
            )
        yield r


def run(source=None, behavior=None, trials=None):
    from .calibration_report import render

    if trials:
        name = item_name(read(trials)["object"])
        meta = INBOX / name / "object.json"
        rigid = meta.exists() and read(meta).get("body_type") == "rigid"
        rows = [
            {
                "name": name,
                "split": "controlled",
                "promotion": False,
                "controlled": analyze_trials(trials, name, rigid),
            }
        ]
    else:
        rows = inputs(source, behavior)
    out = reserve("calibration")
    files = [
        Path(__file__).with_name(f)
        for f in (
            "__main__.py",
            "calibrate.py",
            "calibration_report.py",
            "calibration_demo.py",
            "elastic.py",
            "material_evidence.py",
            "material_trials.py",
            "hand_response.py",
            "actions.py",
            "grip_drive.py",
            "records.py",
            "assets.py",
            "joint_fit.py",
            "joint_sensors.py",
            "motion.py",
        )
    ]
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, str(f.relative_to(ROOT)))
    protocol = {
        "code": {str(f.relative_to(ROOT)): digest(f) for f in files},
        "tolerances": TOL,
        "no_writeback": True,
        "input_files": {},
    }
    for d in [source, behavior]:
        if d:
            for fn in (
                "protocol.json",
                "summary.json",
                "freeze.json",
                "validation.json",
            ):
                if (d / fn).exists():
                    protocol["input_files"][d.name + "/" + fn] = digest(d / fn)
    write(out / "protocol.json", protocol)
    results, fitted = [], {}
    for r in rows:
        row = out / "objects" / (r["name"] + ".json")
        write(row, r)
        if r["split"] == "fit":
            fitted[r["name"]] = digest(row)
        results.append(r)
        print(r["name"], r["split"], flush=True)
    write(
        out / "manifest.json",
        {
            "protocol": digest(out / "protocol.json"),
            "fit": fitted,
            "other": {
                r["name"]: digest(out / "objects" / (r["name"] + ".json"))
                for r in results
                if r["split"] != "fit"
            },
        },
    )
    write(out / "summary.json", {"objects": results, "no_writeback": True})
    render(out, results)
    return out
